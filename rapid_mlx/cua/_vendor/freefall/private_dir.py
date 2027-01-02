"""Owner-only data folders on every OS.

~/.freefall holds the brain's control endpoint (a unix socket on POSIX, a
token file on Windows), the task store, app notes and run logs with typed
text, so nobody else on the machine may write there, or read it.

POSIX uses mode bits (0700). On Windows the mode argument of mkdir only means
something on Python releases with the CVE-2024-4030 fix, and an existing
folder is never looked at, so there a new folder gets a protected ACL here
and the brain reads the ACL of an existing one. The ACL grants only the
current user, SYSTEM and Administrators: the last two can take any file on
the machine anyway, and the user profile's default ACL grants them too.

ctypes only, loaded on Windows only: no new dependency.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from functools import cache
from pathlib import Path

# Well-known SIDs that may hold rights on a private folder besides the user.
SYSTEM = "S-1-5-18"
ADMINISTRATORS = "S-1-5-32-544"
OWNER_RIGHTS = "S-1-3-4"  # stands for the owner, which must itself be trusted
CREATOR_OWNER = "S-1-3-0"  # becomes the creator of a child, who could already write here

ACCESS_ALLOWED = 0
ACCESS_DENIED = 1

# Rights that let someone add, change, delete or re-permission what is inside.
WRITE_RIGHTS = (
    0x0002  # FILE_WRITE_DATA / FILE_ADD_FILE
    | 0x0004  # FILE_APPEND_DATA / FILE_ADD_SUBDIRECTORY
    | 0x0010  # FILE_WRITE_EA
    | 0x0040  # FILE_DELETE_CHILD
    | 0x0100  # FILE_WRITE_ATTRIBUTES
    | 0x00010000  # DELETE
    | 0x00040000  # WRITE_DAC
    | 0x00080000  # WRITE_OWNER
    | 0x10000000  # GENERIC_ALL
    | 0x40000000  # GENERIC_WRITE
)
SYNCHRONIZE = 0x00100000  # grants nothing on its own


def make_private_dir(path: str | Path) -> None:
    """Create `path` (and its parents) with only the owner able to open it.

    A folder that already exists keeps the permissions its owner gave it, as
    `mkdir(mode=0o700, exist_ok=True)` does on POSIX."""
    path = Path(path)
    if sys.platform != "win32":
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        if not path.is_dir():
            raise
        return
    try:
        _set_dacl(path, _private_sddl())
    except OSError as e:
        # The folder is there, with the ACL it inherited (as before this
        # module): say so and carry on rather than stop Freefall starting.
        _warn(f"could not make {path} private ({e}); it keeps the permissions of its parent folder")


def ensure_private_dir(path: str | Path, label: str) -> None:
    """Create `path` private, or check that an existing one still is.

    Others who could only read it are shut out; nothing can have been
    planted, so tightening is safe. Others who could write to it are refused
    with PermissionError and the folder is left as it is. On Windows, a
    security call that fails gives a warning on stderr, not a refusal."""
    path = Path(path)
    if sys.platform == "win32":
        _ensure_private_dir_windows(path, label)
        return
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.stat()
    if info.st_uid == os.getuid() and info.st_mode & 0o077 and not info.st_mode & 0o022:
        # Made earlier under the default umask: others could read it but never
        # write to it, so nothing can have been planted and tightening is safe.
        path.chmod(0o700)
        info = path.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"{label} must be private (0700)")


def _ensure_private_dir_windows(path: Path, label: str) -> None:
    make_private_dir(path)
    try:
        me = _current_user_sid()
        verdict = access_by_others(*_read_security(path), me)
        if verdict == "read":
            _set_dacl(path, _private_sddl())
            verdict = access_by_others(*_read_security(path), me)
    except OSError as e:
        # A Windows security call failed: Freefall cannot tell who may open
        # the folder, so it warns and starts, as it did before this check.
        _warn(f"could not check that {label} is private ({e}); only you, SYSTEM and Administrators should open it")
        return
    if verdict == "read":
        _warn(f"{label} could not be made private: other accounts can still read it")
    elif verdict != "none":
        # Often write inherited from the parent folder (a domain group on an
        # upgraded ~/.freefall): a new folder Freefall makes is private.
        raise PermissionError(
            f"{label} must be private: only you, SYSTEM and Administrators may open it. Other accounts can write "
            "to it: rename it and start Freefall again to get a new private folder"
        )


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def access_by_others(owner: str | None, aces: Iterable[tuple[int, int, int, str]] | None, me: str) -> str:
    """What anyone besides `me`, SYSTEM and Administrators can do to a folder:
    "none", "read" or "write".

    `owner` is the owner's SID, `aces` the DACL as (type, flags, mask, SID)
    and None for a null DACL, which lets everyone do everything. The owner can
    always rewrite the DACL, so an untrusted owner counts as "write". Deny
    entries are ignored: they can only take rights away, so ignoring them
    errs towards refusing. An entry type this does not know counts as
    "write" for the same reason. Inherit-only entries count too: they would
    hand their rights to every file created inside."""
    trusted = {me, SYSTEM, ADMINISTRATORS}
    if aces is None or owner not in trusted:
        return "write"
    access = "none"
    for ace_type, _flags, mask, sid in aces:
        if ace_type == ACCESS_DENIED:
            continue
        if ace_type != ACCESS_ALLOWED:
            return "write"
        if sid in trusted or sid in (OWNER_RIGHTS, CREATOR_OWNER):
            continue
        if mask & WRITE_RIGHTS:
            return "write"
        if mask & ~SYNCHRONIZE:
            access = "read"
    return access


def _private_sddl() -> str:
    """A protected DACL (nothing inherited from the parent) that gives full
    control to SYSTEM, Administrators and the current user, and passes the
    same to everything created inside."""
    return f"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;{_current_user_sid()})"


# ---------------------------------------------------------------- Win32 calls

SE_FILE_OBJECT = 1
OWNER_SECURITY_INFORMATION = 0x1
DACL_SECURITY_INFORMATION = 0x4
PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
SDDL_REVISION_1 = 1
TOKEN_QUERY = 0x8
TOKEN_USER = 1
ERROR_INSUFFICIENT_BUFFER = 122


@cache
def _api():
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    vp = ctypes.c_void_p
    pvp = ctypes.POINTER(vp)

    def bind(dll, name, restype, *argtypes):
        fn = getattr(dll, name)
        fn.restype = restype
        fn.argtypes = list(argtypes)
        return fn

    class Api:
        pass

    api = Api()
    api.ctypes = ctypes
    api.wintypes = wintypes
    api.LocalFree = bind(kernel32, "LocalFree", vp, vp)
    api.CloseHandle = bind(kernel32, "CloseHandle", wintypes.BOOL, wintypes.HANDLE)
    api.GetCurrentProcess = bind(kernel32, "GetCurrentProcess", wintypes.HANDLE)
    api.OpenProcessToken = bind(
        advapi32, "OpenProcessToken", wintypes.BOOL, wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)
    )
    api.GetTokenInformation = bind(
        advapi32,
        "GetTokenInformation",
        wintypes.BOOL,
        wintypes.HANDLE,
        ctypes.c_int,
        vp,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    )
    api.ConvertSidToStringSidW = bind(
        advapi32, "ConvertSidToStringSidW", wintypes.BOOL, vp, ctypes.POINTER(wintypes.LPWSTR)
    )
    api.GetNamedSecurityInfoW = bind(
        advapi32, "GetNamedSecurityInfoW", wintypes.DWORD, wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD,
        pvp, pvp, pvp, pvp, pvp,
    )  # fmt: skip
    api.SetNamedSecurityInfoW = bind(
        advapi32, "SetNamedSecurityInfoW", wintypes.DWORD, wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD,
        vp, vp, vp, vp,
    )  # fmt: skip
    api.ConvertStringSecurityDescriptorToSecurityDescriptorW = bind(
        advapi32,
        "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        wintypes.BOOL,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        pvp,
        ctypes.POINTER(wintypes.ULONG),
    )
    api.GetSecurityDescriptorDacl = bind(
        advapi32,
        "GetSecurityDescriptorDacl",
        wintypes.BOOL,
        vp,
        ctypes.POINTER(wintypes.BOOL),
        pvp,
        ctypes.POINTER(wintypes.BOOL),
    )
    api.GetAce = bind(advapi32, "GetAce", wintypes.BOOL, vp, wintypes.DWORD, pvp)

    class ACL(ctypes.Structure):
        _fields_ = [
            ("AclRevision", wintypes.BYTE),
            ("Sbz1", wintypes.BYTE),
            ("AclSize", wintypes.WORD),
            ("AceCount", wintypes.WORD),
            ("Sbz2", wintypes.WORD),
        ]

    api.ACL = ACL
    return api


def _check(ok, api) -> None:
    if not ok:
        raise api.ctypes.WinError(api.ctypes.get_last_error())


def _sid_string(api, psid) -> str:
    out = api.wintypes.LPWSTR()
    _check(api.ConvertSidToStringSidW(psid, api.ctypes.byref(out)), api)
    try:
        return out.value
    finally:
        api.LocalFree(api.ctypes.cast(out, api.ctypes.c_void_p))


@cache
def _current_user_sid() -> str:
    api = _api()
    ctypes = api.ctypes
    token = api.wintypes.HANDLE()
    _check(api.OpenProcessToken(api.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(token)), api)
    try:
        size = api.wintypes.DWORD()
        if not api.GetTokenInformation(token, TOKEN_USER, None, 0, ctypes.byref(size)):
            if ctypes.get_last_error() != ERROR_INSUFFICIENT_BUFFER:
                raise ctypes.WinError(ctypes.get_last_error())
        buf = ctypes.create_string_buffer(size.value)
        _check(api.GetTokenInformation(token, TOKEN_USER, buf, size, ctypes.byref(size)), api)
        # TOKEN_USER starts with SID_AND_ATTRIBUTES, which starts with the PSID.
        return _sid_string(api, ctypes.c_void_p.from_buffer(buf).value)
    finally:
        api.CloseHandle(token)


def _read_security(path: Path) -> tuple[str, list[tuple[int, int, int, str]] | None]:
    """The owner's SID and the DACL as (type, flags, mask, SID); None for a
    null DACL. Only ACCESS_ALLOWED and ACCESS_DENIED entries have their SID
    right after the mask; other types get an empty SID."""
    api = _api()
    ctypes = api.ctypes
    owner, dacl, sd = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    err = api.GetNamedSecurityInfoW(
        str(path),
        SE_FILE_OBJECT,
        OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
        ctypes.byref(owner),
        None,
        ctypes.byref(dacl),
        None,
        ctypes.byref(sd),
    )
    if err:
        raise ctypes.WinError(err)
    try:
        owner_sid = _sid_string(api, owner)
        if not dacl.value:
            return owner_sid, None
        aces = []
        for i in range(api.ACL.from_address(dacl.value).AceCount):
            ace = ctypes.c_void_p()
            _check(api.GetAce(dacl, i, ctypes.byref(ace)), api)
            ace_type = ctypes.c_ubyte.from_address(ace.value).value
            flags = ctypes.c_ubyte.from_address(ace.value + 1).value
            mask = ctypes.c_uint32.from_address(ace.value + 4).value
            sid = _sid_string(api, ace.value + 8) if ace_type in (ACCESS_ALLOWED, ACCESS_DENIED) else ""
            aces.append((ace_type, flags, mask, sid))
        return owner_sid, aces
    finally:
        api.LocalFree(sd)


def _set_dacl(path: Path, sddl: str) -> None:
    """Replace the DACL of `path` with the one in `sddl`. A "D:P" DACL also
    drops what the folder inherited from its parent."""
    api = _api()
    ctypes = api.ctypes
    sd = ctypes.c_void_p()
    _check(api.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, ctypes.byref(sd), None), api)
    try:
        present, defaulted = api.wintypes.BOOL(), api.wintypes.BOOL()
        dacl = ctypes.c_void_p()
        _check(
            api.GetSecurityDescriptorDacl(sd, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)), api
        )
        info = DACL_SECURITY_INFORMATION
        if sddl.startswith("D:P"):
            info |= PROTECTED_DACL_SECURITY_INFORMATION
        err = api.SetNamedSecurityInfoW(str(path), SE_FILE_OBJECT, info, None, None, dacl, None)
        if err:
            raise ctypes.WinError(err)
    finally:
        api.LocalFree(sd)
