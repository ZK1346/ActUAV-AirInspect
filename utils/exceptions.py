"""
自定义异常类
用于区分不同类型的错误，便于错误处理和恢复
"""


class DroneSystemError(Exception):
    """无人机系统基础异常类"""
    pass


class AirSimConnectionError(DroneSystemError):
    """AirSim连接错误（可恢复）"""
    pass


class AirSimAPIError(DroneSystemError):
    """AirSim API调用错误（可恢复）"""
    pass


class SensorError(DroneSystemError):
    """传感器数据获取错误（可恢复）"""
    pass


class ConfigurationError(DroneSystemError):
    """配置错误（不可恢复，需要修复配置）"""
    pass


class PlanningError(DroneSystemError):
    """路径规划错误（可恢复，可以重试）"""
    pass


class AvoidanceError(DroneSystemError):
    """避障系统错误（可恢复）"""
    pass


class CollisionError(DroneSystemError):
    """碰撞检测错误（严重，需要紧急处理）"""
    pass


class DeadlockError(DroneSystemError):
    """死锁错误（可恢复，可以尝试恢复策略）"""
    pass


class DataCollectionError(DroneSystemError):
    """数据采集错误（可恢复）"""
    pass


class RecoveryError(DroneSystemError):
    """恢复操作失败（严重，可能需要人工干预）"""
    pass

