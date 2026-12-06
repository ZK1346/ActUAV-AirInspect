"""
高度控制锁：确保高度控制命令的唯一性
任何地方要动无人机，必须先拿到控制锁；拿不到就不发命令。
"""
import threading

# 全局控制锁
CONTROL_LOCK = threading.RLock()

def acquire_control_lock():
    """获取控制锁（用于with语句）"""
    return CONTROL_LOCK
