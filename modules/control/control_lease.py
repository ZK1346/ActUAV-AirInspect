"""
控制租约管理器：确保同一时刻只有一个模块能发控制命令

🔥 GPT建议：任何时刻只有一个模块拥有"控制租约(lease)"，只有它能发控制命令
其他模块只能"提出请求"，不能直接发命令。

核心规则：
- 控制命令：只拿 CONTROL_LOCK（尽量不要在里面再读 state）
- 状态读取：只拿 _RPC_LOCK（绝对不要碰 CONTROL_LOCK）
"""

import threading
import time
from typing import Optional, Tuple
from utils.logger import get_logger

logger = get_logger()

# 全局控制租约管理器
_CONTROL_LEASE_MANAGER = None
_LEASE_MANAGER_LOCK = threading.RLock()


class ControlLease:
    """
    控制租约：表示某个模块拥有控制权
    
    Attributes:
        owner: 租约拥有者（模块名，如"MinimalAvoidance"、"TransitionController"）
        acquired_at: 获取时间
        ttl: 超时时间（秒），超过此时间自动释放
    """
    def __init__(self, owner: str, acquired_at: float, ttl: float):
        self.owner = owner
        self.acquired_at = acquired_at
        self.ttl = ttl
    
    def is_expired(self) -> bool:
        """检查租约是否过期"""
        return time.time() - self.acquired_at > self.ttl


class ControlLeaseManager:
    """
    控制租约管理器：管理所有控制命令的权限
    
    核心功能：
    1. acquire(owner, ttl)：获取控制权（带超时自动释放）
    2. release(owner)：释放控制权
    3. check(owner)：检查是否有控制权
    4. get_current_owner()：获取当前拥有者
    """
    def __init__(self):
        self._current_lease: Optional[ControlLease] = None
        self._lock = threading.RLock()
        self._z_frozen: Optional[float] = None  # 冻结的Z值（用于深度图获取等场景）
        self._z_frozen_owner: Optional[str] = None
    
    def acquire(self, owner: str, ttl: float = 1.0) -> bool:
        """
        获取控制租约
        
        Args:
            owner: 租约拥有者（模块名）
            ttl: 超时时间（秒），超过此时间自动释放
        
        Returns:
            bool: 是否成功获取
        """
        with self._lock:
            # 检查当前租约是否过期
            if self._current_lease is not None:
                if self._current_lease.is_expired():
                    logger.warning(f"  ⚠️ 控制租约过期（owner={self._current_lease.owner}），自动释放")
                    self._current_lease = None
                elif self._current_lease.owner != owner:
                    logger.warning(f"  ⚠️ 控制租约已被占用（owner={self._current_lease.owner}），无法获取（请求者={owner}）")
                    return False
                elif self._current_lease.owner == owner:
                    # 🔥 GPT建议：同一个owner续租
                    self._current_lease.acquired_at = time.time()
                    self._current_lease.ttl = ttl
                    logger.debug(f"  ✓ 控制租约已续租（owner={owner}, ttl={ttl}s）")
                    return True
            
            # 获取新租约
            self._current_lease = ControlLease(owner, time.time(), ttl)
            logger.debug(f"  ✓ 控制租约已获取（owner={owner}, ttl={ttl}s）")
            return True
    
    def renew(self, owner: str, ttl: float = 1.0) -> bool:
        """
        🔥 GPT建议：续租（延长租约有效期）
        
        Args:
            owner: 租约拥有者（模块名）
            ttl: 新的超时时间（秒）
        
        Returns:
            bool: 是否成功续租
        """
        with self._lock:
            if self._current_lease is None or self._current_lease.owner != owner:
                logger.warning(f"  ⚠️ 无法续租：租约不存在或不属于{owner}")
                return False
            
            if self._current_lease.is_expired():
                logger.warning(f"  ⚠️ 租约已过期，无法续租")
                self._current_lease = None
                return False
            
            # 续租：更新获取时间和TTL
            self._current_lease.acquired_at = time.time()
            self._current_lease.ttl = ttl
            logger.debug(f"  ✓ 控制租约已续租（owner={owner}, ttl={ttl}s）")
            return True
    
    def release(self, owner: str) -> bool:
        """
        释放控制租约
        
        Args:
            owner: 租约拥有者（模块名）
        
        Returns:
            bool: 是否成功释放
        """
        with self._lock:
            if self._current_lease is None:
                logger.warning(f"  ⚠️ 尝试释放不存在的控制租约（owner={owner}）")
                return False
            
            if self._current_lease.owner != owner:
                logger.warning(f"  ⚠️ 尝试释放他人的控制租约（当前owner={self._current_lease.owner}, 请求者={owner}）")
                return False
            
            self._current_lease = None
            logger.debug(f"  ✓ 控制租约已释放（owner={owner}）")
            
            # 如果释放租约的是冻结Z的拥有者，同时解除冻结
            if self._z_frozen_owner == owner:
                self._z_frozen = None
                self._z_frozen_owner = None
                logger.debug(f"  ✓ Z冻结已解除（owner={owner}）")
            
            return True
    
    def check(self, owner: str) -> bool:
        """
        检查是否有控制权
        
        Args:
            owner: 模块名
        
        Returns:
            bool: 是否有控制权
        """
        with self._lock:
            if self._current_lease is None:
                return False
            
            if self._current_lease.is_expired():
                self._current_lease = None
                return False
            
            return self._current_lease.owner == owner
    
    def get_current_owner(self) -> Optional[str]:
        """获取当前拥有者"""
        with self._lock:
            if self._current_lease is None or self._current_lease.is_expired():
                return None
            return self._current_lease.owner
    
    def freeze_z(self, owner: str, z_value: float) -> bool:
        """
        冻结Z值（用于深度图获取等场景）
        
        Args:
            owner: 模块名（必须拥有控制权）
            z_value: 要冻结的Z值
        
        Returns:
            bool: 是否成功冻结
        """
        with self._lock:
            if not self.check(owner):
                logger.warning(f"  ⚠️ 尝试冻结Z但无控制权（owner={owner}）")
                return False
            
            self._z_frozen = z_value
            self._z_frozen_owner = owner
            logger.debug(f"  ✓ Z值已冻结（owner={owner}, z={z_value:.3f}）")
            return True
    
    def get_frozen_z(self) -> Optional[float]:
        """获取冻结的Z值"""
        with self._lock:
            return self._z_frozen
    
    def clamp_z(self, owner: str, requested_z: float) -> float:
        """
        限制Z值（如果Z被冻结，强制使用冻结值）
        
        Args:
            owner: 模块名
            requested_z: 请求的Z值
        
        Returns:
            float: 实际使用的Z值（如果被冻结，返回冻结值）
        """
        with self._lock:
            if self._z_frozen is not None and self._z_frozen_owner != owner:
                logger.debug(f"  ⚠️ Z值被冻结（frozen={self._z_frozen:.3f}, requested={requested_z:.3f}, owner={owner}），使用冻结值")
                return self._z_frozen
            return requested_z


def get_control_lease_manager() -> ControlLeaseManager:
    """获取全局控制租约管理器（单例）"""
    global _CONTROL_LEASE_MANAGER
    with _LEASE_MANAGER_LOCK:
        if _CONTROL_LEASE_MANAGER is None:
            _CONTROL_LEASE_MANAGER = ControlLeaseManager()
        return _CONTROL_LEASE_MANAGER


# 便捷函数
def acquire_lease(owner: str, ttl: float = 1.0) -> bool:
    """获取控制租约"""
    return get_control_lease_manager().acquire(owner, ttl)


def release_lease(owner: str) -> bool:
    """释放控制租约"""
    return get_control_lease_manager().release(owner)


def check_lease(owner: str) -> bool:
    """检查是否有控制权"""
    return get_control_lease_manager().check(owner)


def freeze_z(owner: str, z_value: float) -> bool:
    """冻结Z值"""
    return get_control_lease_manager().freeze_z(owner, z_value)


def get_frozen_z() -> Optional[float]:
    """获取冻结的Z值"""
    return get_control_lease_manager().get_frozen_z()


def clamp_z(owner: str, requested_z: float) -> float:
    """限制Z值"""
    return get_control_lease_manager().clamp_z(owner, requested_z)


def renew_lease(owner: str, ttl: float = 1.0) -> bool:
    """续租（延长租约有效期）"""
    return get_control_lease_manager().renew(owner, ttl)


def get_current_lease_owner() -> Optional[str]:
    """获取当前控制租约的拥有者"""
    return get_control_lease_manager().get_current_owner()
