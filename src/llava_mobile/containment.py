"""Windows ownership boundary for one invocation and all of its descendants.

The worker starts suspended, joins an unnamed kill-on-close Job Object, then
resumes. The supervisor alone owns the non-inheritable job handle.
"""

import ctypes
from ctypes import wintypes as w
import subprocess
import sys

import psutil


class BasicLimits(ctypes.Structure):
    _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                ("flags", w.DWORD), ("min_ws", ctypes.c_size_t), ("max_ws", ctypes.c_size_t),
                ("active_processes", w.DWORD), ("affinity", ctypes.c_size_t),
                ("priority", w.DWORD), ("scheduling", w.DWORD)]


class IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in
                ("reads", "writes", "other", "read_bytes", "write_bytes", "other_bytes")]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [("basic", BasicLimits), ("io", IoCounters),
                ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]


class WindowsJob:
    def __init__(self, memory_limit_bytes: int, cpu_threads: int):
        if sys.platform != "win32":
            raise RuntimeError("This host supervisor currently requires Windows Job Objects")
        if memory_limit_bytes <= 0:
            raise ValueError("invalid process-tree memory limit")
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        for name, arguments, result in [
            ("CreateJobObjectW", [ctypes.c_void_p, w.LPCWSTR], w.HANDLE),
            ("SetInformationJobObject", [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD], w.BOOL),
            ("QueryInformationJobObject", [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p], w.BOOL),
            ("AssignProcessToJobObject", [w.HANDLE, w.HANDLE], w.BOOL),
            ("TerminateJobObject", [w.HANDLE, w.UINT], w.BOOL),
            ("CloseHandle", [w.HANDLE], w.BOOL),
            ("OpenThread", [w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
            ("ResumeThread", [w.HANDLE], w.DWORD),
        ]:
            function = getattr(self.api, name)
            function.argtypes, function.restype = arguments, result
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self.process = None
        try:
            limits = ExtendedLimits()
            # KILL_ON_JOB_CLOSE | JOB_MEMORY | AFFINITY | PRIORITY_CLASS.
            limits.basic.flags = 0x2000 | 0x0200 | 0x0010 | 0x0020
            cpus = psutil.Process().cpu_affinity()[-cpu_threads:]
            limits.basic.affinity = sum(1 << cpu for cpu in cpus)
            limits.basic.priority = subprocess.BELOW_NORMAL_PRIORITY_CLASS
            limits.job_memory = memory_limit_bytes
            if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.close()
            raise

    def start(self, command, **kwargs) -> subprocess.Popen:
        if self.process is not None:
            raise RuntimeError("a containment object owns exactly one root worker")
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS | 0x00000004  # CREATE_SUSPENDED
        process = subprocess.Popen(command, creationflags=flags, **kwargs)
        self.process = process
        try:
            # CPython retains the real Windows process handle; no PID lookup can
            # accidentally assign an unrelated/reused PID to this job.
            if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
            threads = psutil.Process(process.pid).threads()
            if len(threads) != 1:
                raise RuntimeError("cannot identify the suspended worker's primary thread")
            thread = self.api.OpenThread(0x0002, False, threads[0].id)  # THREAD_SUSPEND_RESUME
            if not thread:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if self.api.ResumeThread(thread) == 0xFFFFFFFF:
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                self.api.CloseHandle(thread)
        except BaseException:
            self.terminate()
            if process.poll() is None:
                process.kill()  # Handles assignment failure before the worker belonged to the job.
            process.wait(timeout=5)
            raise
        return process

    def peak_memory_bytes(self) -> int:
        limits = ExtendedLimits()
        if not self.api.QueryInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return limits.peak_job_memory

    def terminate(self):
        if self.handle and not self.api.TerminateJobObject(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            handle, self.handle = self.handle, None
            if not self.api.CloseHandle(handle):
                raise ctypes.WinError(ctypes.get_last_error())
