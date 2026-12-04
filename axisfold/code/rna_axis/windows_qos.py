"""Per-process Windows HighQoS; no model, thread-count or global power edits.

Reference: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation
"""
import ctypes
from ctypes import wintypes
import os


class PowerState(ctypes.Structure):
    _fields_ = [('Version', wintypes.ULONG), ('ControlMask', wintypes.ULONG), ('StateMask', wintypes.ULONG)]


def _kernel():
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.GetProcessInformation.restype = wintypes.BOOL
    k.SetProcessInformation.argtypes = k.GetProcessInformation.argtypes
    k.SetProcessInformation.restype = wintypes.BOOL
    return k


def _read(k, handle):
    state = PowerState(1, 0, 0)
    if not k.GetProcessInformation(handle, 4, ctypes.byref(state), ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())
    return state


def enable():
    """Request HighQoS for this process only."""
    k = _kernel()
    handle = k.GetCurrentProcess()
    old = _read(k, handle)
    desired = PowerState(1, old.ControlMask | 1, old.StateMask & ~1)
    if not k.SetProcessInformation(handle, 4, ctypes.byref(desired), ctypes.sizeof(desired)):
        raise ctypes.WinError(ctypes.get_last_error())
    current = _read(k, handle)
    if not current.ControlMask & 1 or current.StateMask & 1:
        raise RuntimeError("HighQoS verification failed")
    return {"explicit_high_qos": True}


def enable_default():
    """Best-effort runtime policy; unsupported hosts retain normal execution."""
    import json
    if os.environ.get('P2E4F0_DISABLE_HIGH_QOS') == '1':
        result = {'enabled': False, 'reason': 'explicit runtime override'}
    else:
        try:
            result = enable()
            result['enabled'] = bool(result.get('explicit_high_qos', False))
        except (OSError, AttributeError, RuntimeError) as error:
            result = {'enabled': False, 'reason': str(error)}
    result.update(event='windows_process_qos',
                  priority_and_affinity_unchanged=True,
                  thread_count_unchanged=True)
    print(json.dumps(result), flush=True)
    return result
