"""Reuse native libraries across processes with the same build inputs."""

import hashlib
import logging
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import ripplegw

import jimgw

logger = logging.getLogger(__name__)

_CACHE_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    subprocess.SubprocessError,
    PackageNotFoundError,
)


def private_directory(variable: str, name: str) -> Path:
    """Return a cache directory that only this user can use, and create it if needed.

    Args:
        variable: The environment variable with the absolute path of the directory.
        name: The name of the directory in the cache directory of Jim, without this variable.

    Returns:
        Path: The directory.
    """
    location = os.environ.get(variable)
    if location:
        root = Path(location).expanduser()
    else:
        base = os.environ.get("XDG_CACHE_HOME")
        root = (Path(base) if base else Path.home() / ".cache") / "jimgw" / name
    if not root.is_absolute():
        raise ValueError(f"{variable} must be an absolute path")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    check_private(root)
    return root


def check_private(directory: Path) -> None:
    """Raise an error unless this user owns the directory and no one else can use it.

    Args:
        directory: The directory.
    """
    info = directory.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("The cache must be a private directory owned by this user")


def _probe(*args):
    return subprocess.run(
        list(args), input=b"", check=True, capture_output=True, timeout=30
    ).stdout


def _compiler(name):
    exe = shutil.which(name)
    if not exe:
        raise FileNotFoundError(name)
    path = Path(exe).resolve()
    info = path.stat()
    return (path, info.st_size, info.st_mtime_ns, _probe(exe, "--version"))


def _key(flags, source, include):
    compiler = flags[0]
    identity = [
        "jim-native-v1",
        platform.system(),
        platform.machine(),
        platform.release(),
        jax.__version__,
        version("jaxlib"),
        _compiler(compiler),
        [arg if arg != f"-I{include}" else "-I<generated>" for arg in flags],
    ]
    if compiler == "nvcc":
        host = os.environ.get("NVCC_CCBIN", "g++")
        if Path(host).is_dir():
            host = str(Path(host) / "g++")
        identity.extend(
            [
                _compiler(host),
                os.getenv("NVCC_PREPEND_FLAGS"),
                os.getenv("NVCC_APPEND_FLAGS"),
            ]
        )
    elif "-march=native" in flags:
        identity.append(
            _probe(compiler, "-march=native", "-dM", "-E", "-x", "c++", "-")
        )

    # Ask the compiler for all transitive headers, including the toolkit and JAX FFI.
    dependencies = _probe(
        *(arg for arg in flags if arg != "-shared"), "-M", str(source)
    )
    _, separator, names = os.fsdecode(dependencies).replace("\\\n", " ").partition(":")
    if not separator:
        raise ValueError("Missing compiler dependencies")
    files = {Path(p) for p in shlex.split(names)}
    if source not in files or not any(p.name == "ffi.h" for p in files):
        raise ValueError("Incomplete compiler dependencies")
    # Include generated tables even when preprocessing selects just one target.
    files.update(include.glob("*.inc"))
    key = hashlib.sha256(repr(identity).encode())
    for path in sorted(files, key=lambda p: _label(p, include)):
        key.update(os.fsencode(_label(path, include)) + b"\0")
        with path.open("rb") as stream:
            key.update(hashlib.file_digest(stream, "sha256").digest())
    return key.hexdigest()


def _label(path, include):
    return f"<generated>/{path.name}" if path.parent == include else str(path)


def _read(entry):
    try:
        fd = os.open(entry, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("Unsafe native cache entry")
        digest = stream.read(32)
        data = stream.read()
    if data and digest == hashlib.sha256(entry.name.encode() + data).digest():
        return data
    return None


def _publish(entry, data):
    with TemporaryDirectory(dir=entry.parent) as tmp:
        path = Path(tmp) / "library"
        path.write_bytes(hashlib.sha256(entry.name.encode() + data).digest() + data)
        path.chmod(0o600)
        os.replace(path, entry)


def _packages() -> str:
    """Return a digest of the code of Jim and ripple, which generates the code of the kernels."""
    found = hashlib.sha256()
    for package in (jimgw, ripplegw):
        root = Path(package.__path__[0])
        for path in sorted(root.rglob("*")):
            if path.suffix in (".py", ".h", ".txt"):
                found.update(f"{package.__name__}/{path.relative_to(root)}\0".encode())
                found.update(hashlib.sha256(path.read_bytes()).digest())
    return found.hexdigest()


def generated_code(identity: tuple[object, ...], generate: Callable[[], str]) -> str:
    """Return generated code from the native cache, or generate it and keep it there.

    Args:
        identity: All that the code depends on besides the versions of the packages. Two equal
            identities must give the same code.
        generate: Function that returns the code.

    Returns:
        str: The code.
    """
    if os.name != "posix" or os.getenv("JIM_NATIVE_CACHE_DIR") == "off":
        return generate()
    try:
        versions = [version(name) for name in ("jax", "jaxlib", "numpy")]
        key = repr(("generated-v1", sys.version, versions, _packages(), identity))
        name = hashlib.sha256(key.encode()).hexdigest() + ".src"
        entry = private_directory("JIM_NATIVE_CACHE_DIR", "native") / name
        data = _read(entry)
    except _CACHE_ERRORS as exc:
        logger.warning("Native cache unavailable (%s). Generating the code.", exc)
        return generate()
    if data is not None:
        logger.info("Using the generated code of an earlier run")
        return data.decode()
    code = generate()
    try:
        _publish(entry, code.encode())
    except _CACHE_ERRORS as exc:
        logger.warning("Could not keep the generated code: %s", exc)
    return code


class NativeCache:
    """Track whether one native build was reused, compiled or bypassed."""

    def __init__(self):
        self.status = "disabled"

    def build(self, flags, source, include, output):
        """Copy a verified library into the build directory or compile it there."""
        command = [*flags, str(source), "-o", str(output)]
        entry = None
        self.status = "disabled"
        if os.name == "posix" and os.getenv("JIM_NATIVE_CACHE_DIR") != "off":
            try:
                root = private_directory("JIM_NATIVE_CACHE_DIR", "native")
                key = _key(flags, source, include)
                path = root / (key + ".bin")
                data = _read(path)
                if data is not None:
                    output.write_bytes(data)
                    self.status = "hit"
                    return
                entry = path
            except _CACHE_ERRORS as exc:
                logger.warning("Native cache unavailable (%s). Building locally.", exc)
                self.status = "unavailable"
        subprocess.run(command, check=True)
        if entry is not None:
            try:
                if _key(flags, source, include) != entry.stem:
                    raise ValueError("Native build inputs changed during compilation")
                _publish(entry, output.read_bytes())
                self.status = "miss"
            except _CACHE_ERRORS as exc:
                logger.warning("Unable to save native library (%s).", exc)
                self.status = "unavailable"
