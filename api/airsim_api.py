"""
AirSim API封装
提供统一的AirSim接口，供各个模块使用
"""

import airsim
import numpy as np
import cv2
import math
import time
from typing import Optional, Tuple, Dict, List, Any
from threading import RLock
from utils.logger import get_logger
from modules.control.control_lease import get_control_lease_manager, clamp_z

logger = get_logger()

# 🔥 P0修复：全局RPC锁，防止IOLoop死锁
# 🔥 P0-3修复：双client分离，状态和图像各自有锁
_RPC_LOCK = RLock()
_STATE_RPC_LOCK = RLock()  # 状态查询专用锁
_IMG_RPC_LOCK = RLock()    # 图像获取专用锁


def safe_wait_future(fut: Any, timeout_sec: float = 10.0) -> bool:
    """
    绝对安全的 Future 等待器，彻底根除 AirSim 的 RPC 死锁。
    返回 True 表示正常完成，False 表示超时被强行打断。
    """
    if fut is None:
        return True

    start_time = time.monotonic()
    while time.monotonic() - start_time < timeout_sec:
        try:
            # 兼容各种 AirSim future 版本
            is_done = getattr(fut, "is_done", None)
            if callable(is_done) and is_done():
                return True

            has_result = getattr(fut, "has_result", None)
            if callable(has_result) and has_result():
                return True
        except Exception:
            pass

        # 高频轮询，避免主线程永久阻塞在 join()
        time.sleep(0.1)

    print(f"⚠️ [死锁拦截] AirSim RPC 等待超时 ({timeout_sec}s)！强行释放线程！")
    return False


class AirSimAPI:
    """
    AirSim API封装类
    提供统一的接口供各个模块使用
    """
    
    def _rpc(self, fn, *args, **kwargs):
        """
        🔥 P0修复：RPC调用包装，使用全局锁防止IOLoop死锁
        所有self.client.xxx调用都应该通过这个函数（向后兼容）
        """
        with _RPC_LOCK:
            return fn(*args, **kwargs)
    
    def _rpc_state(self, fn, *args, **kwargs):
        """
        🔥 P0-3修复：状态查询专用RPC包装（使用client_state和_STATE_RPC_LOCK）
        用于StatePoller和get_state_safe
        
        🔥 修复IOLoop死锁：统一使用_RPC_LOCK，确保StatePoller和主线程的RPC调用互斥
        虽然client_state和client是分离的，但IOLoop是全局的，必须互斥
        """
        with _RPC_LOCK:  # 🔥 修复：使用同一个锁，避免IOLoop冲突
            return fn(*args, **kwargs)
    
    def _rpc_img(self, fn, *args, timeout_s: float = 0.8, **kwargs):
        """
        🔥 P0-3修复：图像获取专用RPC包装（使用client_img和_IMG_RPC_LOCK）
        用于get_all_rgb_images等图像获取操作
        
        🔥 修复4：添加锁超时，避免无限等待
        """
        acquired = _IMG_RPC_LOCK.acquire(timeout=timeout_s)
        if not acquired:
            raise TimeoutError("rpc_img_lock_timeout")
        try:
            return fn(*args, **kwargs)
        finally:
            _IMG_RPC_LOCK.release()
    
    def _safe_rpc_state(self):
        """
        🔥 GPT建议：安全获取状态（使用client_state和_STATE_RPC_LOCK）
        用于状态读取，绝对不要在这里面调用控制命令
        """
        return self._rpc_state(self.client_state.getMultirotorState)
    
    def __init__(self, ip: str = None, port: int = 41451, retry_count: int = 3, retry_delay: float = 1.0):
        """
        初始化AirSim连接
        
        Args:
            ip: AirSim IP地址（如果为None，会自动检测WSL2环境）
            port: AirSim 端口
            retry_count: 连接重试次数
            retry_delay: 重试延迟（秒）
        """
        import time
        import os
        
        # 🔥 关键修复：添加IOLoop死锁状态标志
        self._ioloop_deadlocked = False
        
        # 🔥 GPT建议：状态缓存机制（真实数据，不是默认值）
        self._state_cache = None
        self._state_cache_ts = 0.0
        
        # 🔥 修复：update_state_cache节流和cooldown机制
        self._last_cache_update_ts = 0.0  # 上次成功更新的时间戳（用于throttle）
        self._last_cache_fail_ts = 0.0    # 上次失败的时间戳（用于cooldown）
        self._cache_throttle_interval = 0.3  # throttle间隔（秒）
        self._cache_cooldown_interval = 1.5  # cooldown间隔（秒）
        
        # 🔥 GPT建议：StatePoller线程（驱动cache的唯一线程）
        self._poller_thread = None
        self._poller_stop = False
        
        # 🔥 自动检测WSL2环境并获取Windows主机IP
        if ip is None:
            # 先检查环境变量
            ip = os.environ.get('AIRSIM_IP')
            if ip is None:
                # 尝试自动检测WSL2 Windows主机IP
                try:
                    from utils.wsl2_utils import get_airsim_ip
                    ip = get_airsim_ip(default="127.0.0.1")
                    if ip != "127.0.0.1":
                        logger.info(f"检测到WSL2环境，使用Windows主机IP: {ip}")
                except:
                    ip = "127.0.0.1"
        
        self.ip = ip
        self.port = port
        self._connected = False
        
        # 🔥 P0-3修复：双client分离
        # client_state：只用于状态查询（StatePoller + get_state_safe）
        # client_img：只用于图像获取（get_all_rgb_images等）
        # 这样可以避免IOLoop冲突
        
        # 重试连接
        last_error = None
        for attempt in range(retry_count):
            try:
                # 创建状态查询client
                self.client_state = airsim.MultirotorClient(ip=ip, port=port)
                # 创建图像获取client
                self.client_img = airsim.MultirotorClient(ip=ip, port=port)
                
                # 为了向后兼容，保留self.client指向client_state
                self.client = self.client_state
                
                # 🔥 GPT建议：confirmConnection也要走_rpc（虽然初始化时可能还没锁，但为了一致性）
                try:
                    self._rpc_state(self.client_state.confirmConnection)
                    self._rpc_img(self.client_img.confirmConnection)
                except:
                    # 如果_rpc失败（可能锁还没初始化），直接调用
                    self.client_state.confirmConnection()
                    self.client_img.confirmConnection()
                self._connected = True
                return  # 连接成功，退出
            except Exception as e:
                last_error = e
                if attempt < retry_count - 1:
                    print(f"  ⚠️  连接尝试 {attempt + 1}/{retry_count} 失败，{retry_delay}秒后重试...")
                    time.sleep(retry_delay)
                else:
                    # 最后一次尝试失败
                    self._connected = False
                    raise ConnectionError(
                        f"无法连接到 AirSim 模拟器 ({ip}:{port})，已重试 {retry_count} 次\n"
                        f"最后错误: {last_error}\n\n"
                        f"请检查:\n"
                        f"1. AirSim 模拟器是否已启动并完全加载\n"
                        f"2. 端口 {port} 是否正确（检查 settings.json）\n"
                        f"3. 如果在 WSL2 中运行，请确认 AirSim 在 Windows 主机上运行\n"
                        f"4. 防火墙是否阻止了连接\n"
                        f"5. 可以运行 'python test_airsim_connection.py' 进行诊断"
                    ) from last_error
    
    def connect(self):
        """连接AirSim"""
        try:
            self._rpc(self.client.confirmConnection)
            self._connected = True
            return True
        except Exception as e:
            print(f"连接AirSim失败: {e}")
            self._connected = False
            return False
    
    def enable_api_control(self, enabled: bool = True):
        """
        启用/禁用API控制
        
        🔥 GPT建议：启用控制时自动启动StatePoller
        🔥 修复：处理IOLoop已运行的情况
        """
        try:
            self._rpc(self.client.enableApiControl, enabled)
            if enabled:
                self._rpc(self.client.armDisarm, True)
                # 🔥 GPT建议：启用控制时自动启动StatePoller
                # 🔥 P0-3修复：使用5Hz而不是20Hz，避免死锁
                if not (hasattr(self, "_poller_thread") and self._poller_thread and self._poller_thread.is_alive()):
                    self.start_state_poller(5.0)  # 🔥 P0-3修复：自动启动StatePoller（5Hz，避免死锁）
                    logger.info("✅ StatePoller已自动启动（enable_api_control时，5Hz）")
        except RuntimeError as e:
            # 🔥 修复：如果IOLoop已经运行，说明StatePoller已经启动，这是正常的
            error_str = str(e)
            if "IOLoop is already running" in error_str:
                logger.debug(f"  ⚠️ enable_api_control: IOLoop已运行（StatePoller可能已启动），跳过")
                # 如果StatePoller还没启动，尝试启动
                # 🔥 P0-3修复：使用5Hz而不是20Hz，避免死锁
                if enabled and not (hasattr(self, "_poller_thread") and self._poller_thread and self._poller_thread.is_alive()):
                    try:
                        self.start_state_poller(5.0)  # 🔥 P0-3修复：5Hz，避免死锁
                        logger.info("✅ StatePoller已启动（IOLoop已运行时，5Hz）")
                    except:
                        pass  # 如果启动失败，静默处理
                return  # 静默返回，不抛出异常
            else:
                raise  # 其他RuntimeError继续抛出
        except Exception as e:
            # 🔥 修复：其他IOLoop相关错误也处理
            error_str = str(e)
            if "IOLoop" in error_str or "already running" in error_str:
                logger.debug(f"  ⚠️ enable_api_control: IOLoop错误，跳过: {e}")
                return  # 静默返回
            raise  # 其他错误继续抛出
    
    def keep_alive(self):
        """
        保持API连接活跃
        定期调用此方法可以防止AirSim进入安全模式（hover mode）
        AirSim需要定期收到API调用才能保持控制
        同时确保无人机保持武装状态
        
        🔥 紧急修复：完全禁用keep_alive，避免IOLoop死锁
        keep_alive是IOLoop死锁的主要原因，禁用后可以避免大部分死锁
        StatePoller已经在维护连接，禁用keep_alive的影响很小
        """
        # 🔥 紧急修复：完全禁用keep_alive，避免IOLoop死锁
        # keep_alive频繁调用enableApiControl，是IOLoop死锁的主要原因
        # StatePoller已经在维护连接，禁用keep_alive的影响很小
        return
        
        # 以下代码已禁用（保留用于参考）
        # # 🔥 关键修复：如果IOLoop已经死锁，静默返回，不抛出异常
        # if self._ioloop_deadlocked:
        #     return  # 静默返回，不抛出异常
        # 
        # try:
        #     # 定期确认连接和控制（不等待）
        #     self._rpc(self.client.enableApiControl, True)
        #     # 确保无人机保持武装状态（防止被意外解除武装）
        #     self._rpc(self.client.armDisarm, True)
        # except Exception as e:
        #     # 🔥 修复：如果遇到IOLoop错误，设置死锁标志，但静默返回
        #     error_str = str(e)
        #     if "IOLoop" in error_str or "already running" in error_str:
        #         self._ioloop_deadlocked = True  # 标记IOLoop已死锁
        #         logger.warning(f"⚠️ IOLoop死锁检测，设置死锁标志: {e}")
        #         return  # 静默返回，不抛出异常
        #     # 其他错误可以忽略
        #     pass
    
    def takeoff(self, owner: str = "Unknown"):
        """
        起飞
        
        🔥 GPT建议：检查控制租约
        """
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            current_owner = lease_mgr.get_current_owner() or "None(已过期)"
            logger.warning(f"  ⚠️ takeoff()被拒绝：{owner}没有控制租约（当前掌控权在: {current_owner}）")
            return None
        return self._rpc(self.client.takeoffAsync)
    
    def land(self, owner: str = "Unknown"):
        """
        降落（使用AirSim默认速度）
        
        🔥 GPT建议：检查控制租约
        """
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            current_owner = lease_mgr.get_current_owner() or "None(已过期)"
            logger.warning(f"  ⚠️ land()被拒绝：{owner}没有控制租约（当前掌控权在: {current_owner}）")
            return None
        return self._rpc(self.client.landAsync)
    
    def land_with_velocity(self, max_velocity: float = 0.5, owner: str = "Unknown"):
        """
        带速度控制的降落
        
        🔥 GPT建议：检查控制租约，所有运动命令都必须检查
        
        Args:
            max_velocity: 最大降落速度（m/s，默认0.5m/s）
            owner: 调用者模块名（用于租约检查）
        
        Returns:
            Future对象，可以调用.join()等待完成
        """
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            current_owner = lease_mgr.get_current_owner() or "None(已过期)"
            logger.warning(f"  ⚠️ land_with_velocity()被拒绝：{owner}没有控制租约（当前掌控权在: {current_owner}）")
            return None
        
        import airsim
        import time
        
        # 获取当前位置
        current_pos = self.get_position()
        if current_pos is None:
            logger.warning("⚠️ 无法获取位置，使用默认降落")
            return self._rpc(self.client.landAsync)
        
        target_z = 0.0  # 地面高度（NED坐标系）
        current_z = current_pos[2]
        
        # 如果已经在接近地面，直接降落
        if current_z > -0.5:  # 高度<0.5m
            return self._rpc(self.client.landAsync)
        
        # 使用速度控制缓慢降落（绝不在短周期速度指令上 join）
        def controlled_land(vz: float = 1.0, timeout_sec: float = 20.0):
            """控制速度降落（带绝对超时，避免线程永久阻塞）"""
            start_land = time.monotonic()
            while time.monotonic() - start_land < timeout_sec:
                current_pos_check = self.get_position()
                if current_pos_check is None:
                    time.sleep(0.2)
                    continue

                current_z_check = current_pos_check[2]

                # 离地表 0.5 米以内：发送最终 land 指令，最多等待 5 秒
                if current_z_check > -0.5:
                    fut = self._rpc(self.client.landAsync)
                    safe_wait_future(fut, timeout_sec=5.0)
                    break

                # 计算下降速度（限制在max_velocity内，保持向下为正）
                z_error = target_z - current_z_check  # NED坐标系：向下为正
                cmd_vz = min(max(0.1, float(vz)), min(max_velocity, abs(z_error) * 0.5))

                # 核心修复：只发送异步命令，不在这里 join
                self._rpc(self.client.moveByVelocityAsync, 0.0, 0.0, cmd_vz, 0.2)
                time.sleep(0.2)
        
        # 在后台线程中执行
        import threading
        land_thread = threading.Thread(target=controlled_land, daemon=False)
        land_thread.start()
        
        # 返回一个Future对象（简化接口）
        class LandFuture:
            def __init__(self, thread):
                self.thread = thread
            
            def join(self, timeout_sec: float = 20.0):
                """兼容接口：使用轮询等待线程结束，避免无限阻塞。"""
                start = time.monotonic()
                while self.thread.is_alive() and (time.monotonic() - start) < timeout_sec:
                    time.sleep(0.1)
                return not self.thread.is_alive()
        
        return LandFuture(land_thread)
    
    def hover(self, owner: str = "Unknown"):
        """
        悬停（保持当前位置）
        
        🔥 GPT建议：检查控制租约，只有拥有租约的模块才能发命令
        
        Args:
            owner: 调用者模块名（用于租约检查）
        """
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            logger.warning(f"  ⚠️ hover()被拒绝：{owner}没有控制租约（当前owner={lease_mgr.get_current_owner()}）")
            return None
        
        return self._rpc(self.client.hoverAsync)
    
    def get_position(self) -> Optional[Tuple[float, float, float]]:
        """
        获取当前位置（优先读cache，读不到再尝试一次RPC）
        
        🔥 GPT建议：优先读cache，不要到处现读RPC
        """
        # 🔥 GPT建议：优先读cache
        pose = self.get_cached_pose(max_age_s=1.0)
        if pose is not None:
            return (pose[0], pose[1], pose[2])
        
        # Cache为空或过期，尝试一次RPC更新
        try:
            if self.update_state_cache():
                pose = self.get_cached_pose(max_age_s=1.0)
                if pose is not None:
                    return (pose[0], pose[1], pose[2])
        except Exception as e:
            logger.debug(f"get_position更新cache失败: {e}")
        
        # 租约/长耗时 takeoff 后 update_state_cache 可能被节流拒绝，但 StatePoller 仍写过缓存；
        # 返回略过期的 NED 位姿优于 None（避免跳过爬升、YOLO 世界点推算失败）
        if self._state_cache is not None:
            try:
                pos = self._state_cache.kinematics_estimated.position
                return (float(pos.x_val), float(pos.y_val), float(pos.z_val))
            except Exception:
                pass
        
        return None
    
    def get_orientation(self) -> Optional[Tuple[float, float, float, float]]:
        """
        获取当前姿态（四元数 w, x, y, z）
        
        🔥 GPT建议：优先读cache，不要到处现读RPC
        """
        # 🔥 GPT建议：优先读cache
        if self._state_cache is not None and time.time() - self._state_cache_ts < 1.0:
            try:
                ori = self._state_cache.kinematics_estimated.orientation
                return (ori.w_val, ori.x_val, ori.y_val, ori.z_val)
            except Exception:
                pass
        
        # Cache为空或过期，尝试一次RPC更新
        # 🔥 C: 看返回值，不try/raise（update_state_cache现在不会抛出异常）
        if self.update_state_cache():
            if self._state_cache is not None:
                ori = self._state_cache.kinematics_estimated.orientation
                return (ori.w_val, ori.x_val, ori.y_val, ori.z_val)
        
        if self._state_cache is not None:
            try:
                ori = self._state_cache.kinematics_estimated.orientation
                return (float(ori.w_val), float(ori.x_val), float(ori.y_val), float(ori.z_val))
            except Exception:
                pass
        
        return None
    
    def get_velocity(self) -> Optional[Tuple[float, float, float]]:
        """
        获取当前速度
        
        🔥 GPT建议：优先读cache，不要到处现读RPC
        """
        # 🔥 GPT建议：优先读cache
        if self._state_cache is not None and time.time() - self._state_cache_ts < 1.0:
            try:
                vel = self._state_cache.kinematics_estimated.linear_velocity
                return (vel.x_val, vel.y_val, vel.z_val)
            except Exception:
                pass
        
        # Cache为空或过期，尝试一次RPC更新
        # 🔥 C: 看返回值，不try/raise（update_state_cache现在不会抛出异常）
        if self.update_state_cache():
            if self._state_cache is not None:
                vel = self._state_cache.kinematics_estimated.linear_velocity
                return (vel.x_val, vel.y_val, vel.z_val)
        
        return None
    
    def get_state(self) -> Optional[Dict]:
        """
        获取完整状态
        
        🔥 GPT建议：优先读cache，不要到处现读RPC
        """
        # 🔥 GPT建议：优先读cache
        if self._state_cache is not None and time.time() - self._state_cache_ts < 1.0:
            try:
                pos = self._state_cache.kinematics_estimated.position
                ori = self._state_cache.kinematics_estimated.orientation
                vel = self._state_cache.kinematics_estimated.linear_velocity
                return {
                    'position': (pos.x_val, pos.y_val, pos.z_val),
                    'orientation': (ori.w_val, ori.x_val, ori.y_val, ori.z_val),
                    'velocity': (vel.x_val, vel.y_val, vel.z_val)
                }
            except Exception:
                pass
        
        # Cache为空或过期，尝试一次RPC更新
        # 🔥 C: 看返回值，不try/raise（update_state_cache现在不会抛出异常）
        if self.update_state_cache():
            if self._state_cache is not None:
                pos = self._state_cache.kinematics_estimated.position
                ori = self._state_cache.kinematics_estimated.orientation
                vel = self._state_cache.kinematics_estimated.linear_velocity
                return {
                    'position': (pos.x_val, pos.y_val, pos.z_val),
                    'orientation': (ori.w_val, ori.x_val, ori.y_val, ori.z_val),
                    'velocity': (vel.x_val, vel.y_val, vel.z_val)
                }
        
        return None
    
    def get_drone_state(self) -> Optional[Dict]:
        """获取无人机状态（get_state的别名，兼容性方法）"""
        try:
            return self.get_state()
        except Exception as e:
            print(f"获取无人机状态失败: {e}")
            return None
    
    def getMultirotorState(self):
        """
        获取多旋翼状态（直接返回 AirSim 状态对象）
        
        🔥 GPT建议：优先读cache，不要到处现读RPC
        ⚠️ 注意：此方法可能返回None，建议使用get_state_safe()
        """
        # 🔥 GPT建议：优先读cache
        if self._state_cache is not None and time.time() - self._state_cache_ts < 1.0:
            return self._state_cache
        
        # Cache为空或过期，尝试一次RPC更新
        # 🔥 C: 看返回值，不try/raise（update_state_cache现在不会抛出异常）
        if self.update_state_cache():
            return self._state_cache
        
        return None
    
    def get_state_safe(self, max_age_s: float = 0.5):
        """
        🔥 P0-2修复：强保证状态接口，永不返回None
        
        三层级保证：
        1. fresh cache（poller更新的，<=max_age）
        2. stale cache（过期但仍返回，用于导航不中断）
        3. rpc fallback（缓存没有/太旧时尝试一次RPC）
        
        即使RPC失败，也返回stale cache，不要返回None。
        "返回None"是无限循环和任务中止的根源之一。
        
        Args:
            max_age_s: 缓存最大年龄（秒），超过此值尝试RPC更新
        
        Returns:
            AirSim状态对象（永不返回None）
        
        Raises:
            RuntimeError: 如果所有方法都失败（极少发生）
        """
        current_time = time.time()
        
        # 1) fresh cache
        if self._state_cache is not None and (current_time - self._state_cache_ts) <= max_age_s:
            return self._state_cache
        
        # 🔥 修复：如果IOLoop已死锁，直接返回stale cache，不尝试RPC
        # 这样可以避免StatePoller和主线程同时尝试运行IOLoop
        if self._ioloop_deadlocked:
            if self._state_cache is not None:
                logger.debug(f"get_state_safe: IOLoop死锁，直接返回stale cache（年龄={current_time - self._state_cache_ts:.2f}s）")
                return self._state_cache
            # 如果连stale cache都没有，尝试一次RPC（可能会失败，但至少尝试）
        
        # 2) rpc fallback（只尝试一次，别重试太多）
        try:
            st = self._safe_rpc_state()
            if st is not None:
                self._state_cache = st
                self._state_cache_ts = current_time
                # 🔥 修复：如果RPC成功，清除死锁标志
                self._ioloop_deadlocked = False
                return st
        except Exception as e:
            error_str = str(e)
            if "IOLoop" in error_str or "already running" in error_str:
                # 🔥 修复：如果RPC失败是因为IOLoop死锁，设置死锁标志
                self._ioloop_deadlocked = True
                logger.debug(f"get_state_safe RPC失败: IOLoop死锁，使用stale cache")
            else:
                logger.debug(f"get_state_safe RPC失败: {e}，使用stale cache")
        
        # 3) stale cache（兜底）
        if self._state_cache is not None:
            logger.debug(f"get_state_safe使用stale cache（年龄={current_time - self._state_cache_ts:.2f}s）")
            return self._state_cache
        
        # 4) 真的没办法（极少发生）：抛异常或返回一个明确的失败对象，而不是None
        raise RuntimeError("State unavailable: no cache and RPC failed")
    
    def get_front_rgb(self) -> Optional[np.ndarray]:
        """
        获取前视RGB图像
        
        🔥 GPT建议：simGetImages必须走_rpc，防止并发触发IOLoop
        """
        try:
            # 🔥 P0-3修复：使用client_img和_rpc_img
            image_responses = self._rpc_img(self.client_img.simGetImages, [
                airsim.ImageRequest("FrontRGB", airsim.ImageType.Scene, False, False)
            ])
            
            if image_responses and len(image_responses) > 0:
                image_response = image_responses[0]
                if image_response and len(image_response.image_data_uint8) > 0:
                    img1d = np.frombuffer(image_response.image_data_uint8, dtype=np.uint8)
                    front_rgb = img1d.reshape(image_response.height, image_response.width, 3)
                    front_rgb = cv2.cvtColor(front_rgb, cv2.COLOR_BGR2RGB)
                    return front_rgb
        except Exception as e:
            logger.debug(f"获取前视RGB图像失败: {e}")
        return None

    def get_downward_rgb(self) -> Optional[np.ndarray]:
        """
        获取垂直向下配置的 RGB（DownwardRGB）。
        与 get_front_rgb 一致走 _rpc_img，避免 IOLoop 死锁。
        """
        try:
            image_responses = self._rpc_img(self.client_img.simGetImages, [
                airsim.ImageRequest("DownwardRGB", airsim.ImageType.Scene, False, False)
            ])
            if image_responses and len(image_responses) > 0:
                image_response = image_responses[0]
                if image_response and len(image_response.image_data_uint8) > 0:
                    img1d = np.frombuffer(image_response.image_data_uint8, dtype=np.uint8)
                    rgb = img1d.reshape(image_response.height, image_response.width, 3)
                    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
                    return rgb
        except Exception as e:
            logger.debug(f"获取下视RGB图像失败: {e}")
        return None

    def descend_by(self, dz_m: float, velocity: float = 2.0, owner: str = "Unknown") -> bool:
        """
        相对当前位置下降 dz_m（米）。AirSim NED：+Z 向下，故 target_z = z + |dz|。
        """
        pos = self.get_position()
        if pos is None or len(pos) < 3:
            return False
        target_z = float(pos[2]) + abs(float(dz_m))
        fut = self.move_to_position(float(pos[0]), float(pos[1]), target_z, velocity=float(velocity), owner=owner)
        if fut is None:
            return False
        return bool(safe_wait_future(fut, timeout_sec=max(20.0, abs(float(dz_m)) / max(0.3, float(velocity)) * 2.5)))

    def move_relative(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        velocity: float = 4.0,
        yaw: Optional[float] = None,
        owner: str = "Unknown",
    ):
        """在当前 NED 位置基础上平移 (dx, dy, dz)，再调用 move_to_position。"""
        pos = self.get_position()
        if pos is None or len(pos) < 3:
            logger.warning("move_relative: 无有效位置")
            return None
        return self.move_to_position(
            float(pos[0]) + float(x),
            float(pos[1]) + float(y),
            float(pos[2]) + float(z),
            velocity=float(velocity),
            yaw=yaw,
            owner=owner,
        )
    
    def get_front_depth(self) -> Optional[np.ndarray]:
        """
        获取前视深度图
        
        🔥 GPT建议：simGetImages必须走_rpc，防止并发触发IOLoop
        """
        try:
            image_responses = self._rpc(self.client.simGetImages, [
                airsim.ImageRequest("FrontDepth", airsim.ImageType.DepthPlanar, True, False)
            ])
            
            if image_responses and len(image_responses) > 0 and image_responses[0] and image_responses[0].image_data_float:
                depth_array = np.array(image_responses[0].image_data_float, dtype=np.float32)
                return depth_array.reshape(image_responses[0].height, image_responses[0].width)
        except Exception as e:
            logger.debug(f"获取前视深度图失败: {e}")
        return None
    
    def get_downward_depth(self) -> Optional[np.ndarray]:
        """
        获取下视深度图
        
        🔥 GPT建议：simGetImages必须走_rpc，防止并发触发IOLoop
        """
        try:
            image_responses = self._rpc(self.client.simGetImages, [
                airsim.ImageRequest("DownwardDepth", airsim.ImageType.DepthPlanar, True, False)
            ])
            
            if image_responses and len(image_responses) > 0 and image_responses[0] and image_responses[0].image_data_float:
                depth_array = np.array(image_responses[0].image_data_float, dtype=np.float32)
                return depth_array.reshape(image_responses[0].height, image_responses[0].width)
        except Exception as e:
            logger.debug(f"获取下视深度图失败: {e}")
        return None
    
    def get_depth_images(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        批量获取深度图
        
        🔥 GPT建议：simGetImages必须走_rpc，防止并发触发IOLoop
        """
        try:
            image_responses = self._rpc(self.client.simGetImages, [
                airsim.ImageRequest("FrontDepth", airsim.ImageType.DepthPlanar, True, False),
                airsim.ImageRequest("DownwardDepth", airsim.ImageType.DepthPlanar, True, False)
            ])
            
            front_depth = None
            if image_responses[0] and image_responses[0].image_data_float:
                depth_array = np.array(image_responses[0].image_data_float, dtype=np.float32)
                front_depth = depth_array.reshape(image_responses[0].height, image_responses[0].width)
            
            downward_depth = None
            if len(image_responses) > 1 and image_responses[1] and image_responses[1].image_data_float:
                depth_array = np.array(image_responses[1].image_data_float, dtype=np.float32)
                downward_depth = depth_array.reshape(image_responses[1].height, image_responses[1].width)
            
            return front_depth, downward_depth
        except Exception as e:
            print(f"获取深度图失败: {e}")
        return None, None
    
    def get_rgb_images(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        批量获取RGB图像（前视+下视）
        
        🔥 GPT建议：simGetImages必须走_rpc，防止并发触发IOLoop
        """
        try:
            image_responses = self._rpc(self.client.simGetImages, [
                airsim.ImageRequest("FrontRGB", airsim.ImageType.Scene, False, False),
                airsim.ImageRequest("DownwardRGB", airsim.ImageType.Scene, False, False)
            ])
            
            front_rgb = None
            if image_responses[0] and len(image_responses[0].image_data_uint8) > 0:
                img1d = np.frombuffer(image_responses[0].image_data_uint8, dtype=np.uint8).copy()  # 🔥 修复：必须copy
                front_rgb = img1d.reshape(image_responses[0].height, image_responses[0].width, 3).copy()  # 🔥 修复：必须copy
                front_rgb = cv2.cvtColor(front_rgb, cv2.COLOR_BGR2RGB).copy()  # 🔥 修复：必须copy
            
            downward_rgb = None
            if len(image_responses) > 1 and image_responses[1] and len(image_responses[1].image_data_uint8) > 0:
                img1d = np.frombuffer(image_responses[1].image_data_uint8, dtype=np.uint8).copy()  # 🔥 修复：必须copy
                downward_rgb = img1d.reshape(image_responses[1].height, image_responses[1].width, 3).copy()  # 🔥 修复：必须copy
                downward_rgb = cv2.cvtColor(downward_rgb, cv2.COLOR_BGR2RGB).copy()  # 🔥 修复：必须copy
            
            return front_rgb, downward_rgb
        except Exception as e:
            print(f"获取RGB图像失败: {e}")
        return None, None
    
    def get_all_rgb_images(self) -> Dict[str, Optional[np.ndarray]]:
        """
        获取所有RGB图像（前视、下视、左视、右视）
        
        Returns:
            字典，包含 'front', 'downward', 'left', 'right' 四个方向的图像（总是返回字典，不会返回None）
        """
        # 🔥 关键修复：确保总是返回字典，即使出错也返回空字典
        images = {'front': None, 'downward': None, 'left': None, 'right': None, 'back': None}
        
        # 🔥 修复：添加重试机制（最多重试2次），处理"Existing exports of data: object cannot be re-sized"错误
        max_retries = 2
        for retry in range(max_retries):
            try:
                # 🔥 P0-3修复：使用client_img和_rpc_img，防止IOLoop冲突
                # 获取基础相机（front, downward, left, right, back）
                # 注意：back相机可能不存在，如果不存在会返回None，但不影响其他相机
                try:
                    image_responses = self._rpc_img(self.client_img.simGetImages, [
                        airsim.ImageRequest("FrontRGB", airsim.ImageType.Scene, False, False),
                        airsim.ImageRequest("DownwardRGB", airsim.ImageType.Scene, False, False),
                        airsim.ImageRequest("LeftRGB", airsim.ImageType.Scene, False, False),
                        airsim.ImageRequest("RightRGB", airsim.ImageType.Scene, False, False),
                        airsim.ImageRequest("BackRGB", airsim.ImageType.Scene, False, False)
                    ], timeout_s=0.8)
                    # 成功获取，跳出重试循环
                    break
                except TimeoutError:
                    logger.warning(f"⚠️ get_all_rgb_images 锁超时（0.8秒），返回空字典...")
                    return images
            except Exception as e:
                error_str = str(e)
                if "IOLoop" in error_str or "already running" in error_str:
                    # 🔥 修复：IOLoop错误时，立即返回空字典，不要继续尝试
                    logger.warning(f"⚠️ get_all_rgb_images IOLoop错误: {e}，返回空字典...")
                    return images  # 返回空字典
                elif "Existing exports" in error_str or "cannot be re-sized" in error_str:
                    # 🔥 修复：共享内存错误，等待更长时间后重试（0.5秒）
                    if retry < max_retries - 1:
                        logger.warning(f"⚠️ get_all_rgb_images 共享内存错误（重试 {retry+1}/{max_retries}）: {e}")
                        time.sleep(0.5)  # 🔥 修复：等待0.5秒后重试（从0.2秒增加到0.5秒）
                        continue
                    else:
                        logger.warning(f"⚠️ get_all_rgb_images 共享内存错误（重试失败）: {e}，返回空字典...")
                        return images
                else:
                    # 其他错误也返回空字典
                    if retry < max_retries - 1:
                        logger.warning(f"⚠️ get_all_rgb_images 错误（重试 {retry+1}/{max_retries}）: {e}")
                        time.sleep(0.1)  # 等待0.1秒后重试
                        continue
                    else:
                        logger.warning(f"⚠️ get_all_rgb_images 错误（重试失败）: {e}，返回空字典...")
                        return images
        
        # 处理图像响应
        try:
            # 🔥 修复：确保image_responses不为None
            if image_responses is None:
                logger.warning("⚠️ get_all_rgb_images: image_responses为None，返回空字典")
                return images
            
            # 前视
            if len(image_responses) > 0 and image_responses[0] and len(image_responses[0].image_data_uint8) > 0:
                img1d = np.frombuffer(image_responses[0].image_data_uint8, dtype=np.uint8).copy()  # 🔥 修复：必须copy
                front_rgb = img1d.reshape(image_responses[0].height, image_responses[0].width, 3).copy()  # 🔥 修复：必须copy
                images['front'] = cv2.cvtColor(front_rgb, cv2.COLOR_BGR2RGB).copy()  # 🔥 修复：必须copy
            else:
                images['front'] = None
            
            # 下视
            if len(image_responses) > 1 and image_responses[1] and len(image_responses[1].image_data_uint8) > 0:
                img1d = np.frombuffer(image_responses[1].image_data_uint8, dtype=np.uint8).copy()  # 🔥 修复：必须copy
                downward_rgb = img1d.reshape(image_responses[1].height, image_responses[1].width, 3).copy()  # 🔥 修复：必须copy
                images['downward'] = cv2.cvtColor(downward_rgb, cv2.COLOR_BGR2RGB).copy()  # 🔥 修复：必须copy
            else:
                images['downward'] = None
            
            # 左视
            if len(image_responses) > 2 and image_responses[2] and len(image_responses[2].image_data_uint8) > 0:
                img1d = np.frombuffer(image_responses[2].image_data_uint8, dtype=np.uint8).copy()  # 🔥 修复：必须copy
                left_rgb = img1d.reshape(image_responses[2].height, image_responses[2].width, 3).copy()  # 🔥 修复：必须copy
                images['left'] = cv2.cvtColor(left_rgb, cv2.COLOR_BGR2RGB).copy()  # 🔥 修复：必须copy
            else:
                images['left'] = None
            
            # 右视
            if len(image_responses) > 3 and image_responses[3] and len(image_responses[3].image_data_uint8) > 0:
                img1d = np.frombuffer(image_responses[3].image_data_uint8, dtype=np.uint8).copy()  # 🔥 修复：必须copy
                right_rgb = img1d.reshape(image_responses[3].height, image_responses[3].width, 3).copy()  # 🔥 修复：必须copy
                images['right'] = cv2.cvtColor(right_rgb, cv2.COLOR_BGR2RGB).copy()  # 🔥 修复：必须copy
            else:
                images['right'] = None
            
            # 后视（back，如果存在）
            if len(image_responses) > 4 and image_responses[4] and len(image_responses[4].image_data_uint8) > 0:
                img1d = np.frombuffer(image_responses[4].image_data_uint8, dtype=np.uint8).copy()  # 🔥 修复：必须copy
                back_rgb = img1d.reshape(image_responses[4].height, image_responses[4].width, 3).copy()  # 🔥 修复：必须copy
                images['back'] = cv2.cvtColor(back_rgb, cv2.COLOR_BGR2RGB).copy()  # 🔥 修复：必须copy
            else:
                images['back'] = None
        except Exception as e:
            logger.warning(f"⚠️ get_all_rgb_images 处理图像失败: {e}，返回部分结果")
            # 返回已有的部分结果（images字典已初始化）
        
        return images  # 🔥 关键修复：总是返回字典，不会返回None
    
    def get_lidar_points(self, lidar_name: str = "LidarSensor", timeout: float = 0.5) -> Optional[np.ndarray]:
        """
        获取LiDAR点云（带超时保护）
        
        Args:
            lidar_name: LiDAR名称，默认 "LidarSensor"（与settings.json一致）
            timeout: 超时时间（秒），默认0.5秒
        """
        # 在获取LiDAR前发送keep-alive，防止连接丢失
        # 🔥 紧急修复：移除keep_alive调用，避免IOLoop死锁
        # self.keep_alive()  # ❌ 已禁用
        try:
            import signal
            
            # 使用超时机制（如果支持）
            start_time = time.time()
            # 尝试获取LiDAR数据
            lidar_data = self._rpc(self.client.getLidarData, lidar_name=lidar_name)
            
            # 检查是否超时
            elapsed = time.time() - start_time
            if elapsed > timeout:
                # 超时，返回None（避免阻塞）
                if not hasattr(self, '_last_lidar_timeout_time'):
                    self._last_lidar_timeout_time = 0.0
                if time.time() - self._last_lidar_timeout_time > 5.0:  # 每5秒打印一次
                    print(f"    ⚠️  LiDAR获取超时 ({elapsed:.2f}s > {timeout}s)")
                    self._last_lidar_timeout_time = time.time()
                return None
            
            if lidar_data and lidar_data.point_cloud:
                point_cloud = np.array(lidar_data.point_cloud, dtype=np.float32)
                if len(point_cloud) > 0:
                    return point_cloud.reshape(-1, 3)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            # 静默失败，不打印错误（避免刷屏）
            # 如果LiDAR不存在，返回None即可
            if not hasattr(self, '_last_lidar_error_time'):
                self._last_lidar_error_time = 0.0
            if time.time() - self._last_lidar_error_time > 5.0:  # 每5秒打印一次
                print(f"    ⚠️  LiDAR获取异常: {e}")
                self._last_lidar_error_time = time.time()
        return None
    
    def get_all_sensors(self) -> Dict:
        """获取所有传感器数据"""
        # 🔥 紧急修复：移除keep_alive调用，避免IOLoop死锁
        # self.keep_alive()  # ❌ 已禁用
        front_depth, downward_depth = self.get_depth_images()
        
        # self.keep_alive()  # ❌ 已禁用
        front_rgb, downward_rgb = self.get_rgb_images()
        
        # self.keep_alive()  # ❌ 已禁用
        lidar_points = self.get_lidar_points()
        
        # self.keep_alive()  # ❌ 已禁用
        state = self.get_state()
        
        return {
            'front_depth': front_depth,
            'downward_depth': downward_depth,
            'front_rgb': front_rgb,
            'downward_rgb': downward_rgb,
            'lidar_points': lidar_points,
            'position': state['position'],
            'orientation': state['orientation'],
            'velocity': state['velocity']
        }
    
    def move_to_position(self, x: float, y: float, z: float, velocity: float = 5.0, yaw: Optional[float] = None, owner: str = "Unknown"):
        """
        移动到指定位置
        
        🔥 GPT建议：检查控制租约，所有运动命令都必须检查
        
        Args:
            x, y, z: 目标位置
            velocity: 速度（m/s）
            yaw: yaw角度（度），如果提供则朝向该方向
            owner: 调用者模块名（用于租约检查）
        """
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            current_owner = lease_mgr.get_current_owner() or "None(已过期)"
            logger.warning(f"⚠️ move_to_position()被拒绝：{owner}没有控制租约。(当前掌控权在: {current_owner} 手里)")
            return None
        
        import airsim
        # 🔥 GPT建议：如果Z被冻结，强制使用冻结值
        z_clamped = clamp_z(owner, z)
        if z_clamped != z:
            logger.debug(f"  ⚠️ z被限制：{z:.3f} → {z_clamped:.3f}（Z被冻结）")
        
        if yaw is not None:
            yaw_mode = airsim.YawMode(is_rate=False, yaw_or_rate=yaw)
            return self._rpc(self.client.moveToPositionAsync, x, y, z_clamped, velocity, yaw_mode=yaw_mode)
        else:
            return self._rpc(self.client.moveToPositionAsync, x, y, z_clamped, velocity)
    
    def move_by_velocity(self, vx: float, vy: float, vz: float, duration: float = 0.1, owner: str = "Unknown"):
        """
        按速度移动
        
        🔥 GPT建议：检查控制租约，只有拥有租约的模块才能发命令
        
        Args:
            vx, vy, vz: 速度分量（m/s）
            duration: 持续时间（秒）
            owner: 调用者模块名（用于租约检查）
        """
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            logger.warning(f"  ⚠️ move_by_velocity()被拒绝：{owner}没有控制租约（当前owner={lease_mgr.get_current_owner()}）")
            return None
        
        # 🔥 GPT建议：如果Z被冻结，强制使用冻结值
        vz_clamped = clamp_z(owner, vz)
        if vz_clamped != vz:
            logger.debug(f"  ⚠️ vz被限制：{vz:.3f} → {vz_clamped:.3f}（Z被冻结）")
        
        return self._rpc(self.client.moveByVelocityAsync, vx, vy, vz_clamped, duration)
    
    def move_by_velocity_with_yaw(self, vx: float, vy: float, vz: float, 
                                  yaw: float, duration: float = 0.1, tag: str = "", owner: str = "Unknown"):
        """
        🔥 按速度移动，同时控制yaw（机头朝向）
        
        Args:
            vx, vy, vz: 速度分量（m/s）
            yaw: yaw角度（弧度），机头朝向
            duration: 持续时间（秒）
            tag: 指令来源标签（P0++: 必须提供，用于追踪谁在发vz命令）
            owner: 调用者模块名（用于租约检查）
        """
        # P0++: 强制所有velocity指令都必须带tag
        assert tag, f"move_by_velocity_with_yaw must have tag (vx={vx:.2f} vy={vy:.2f} vz={vz:.2f})"
        
        # 🔥 GPT建议：检查控制租约
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            logger.warning(f"  ⚠️ move_by_velocity_with_yaw()被拒绝：{owner}没有控制租约（当前owner={lease_mgr.get_current_owner()}）")
            return None
        
        import airsim
        import math
        # P0: 打印指令来源和参数（用于追踪高度异常降低问题）
        logger.info(f"[cmd] tag={tag} vx={vx:.2f} vy={vy:.2f} vz={vz:.2f} yaw={math.degrees(yaw):.1f}deg dur={duration:.2f}s owner={owner}")
        
        # 🔥 GPT建议：如果Z被冻结，强制使用冻结值
        vz_clamped = clamp_z(owner, vz)
        if vz_clamped != vz:
            logger.debug(f"  ⚠️ vz被限制：{vz:.3f} → {vz_clamped:.3f}（Z被冻结）")
        
        # 🔥 Patch A: 使用MaxDegreeOfFreedom允许独立控制x/y/z + yaw
        # ForwardOnly会"牵制"yaw，尤其在vx=vy≈0时可能不支持原地旋转
        yaw_mode = airsim.YawMode(is_rate=False, yaw_or_rate=math.degrees(yaw))
        fut = self._rpc(self.client.moveByVelocityAsync,
            vx, vy, vz_clamped, duration,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,  # ✅ 修复：允许独立控制yaw
            yaw_mode=yaw_mode
        )
        
        # P0: 打印最终调用的AirSim API名称和实参
        logger.debug(f"[api_call] moveByVelocityAsync(vx={vx:.3f},vy={vy:.3f},vz={vz_clamped:.3f},dur={duration:.3f},yaw={math.degrees(yaw):.1f}deg,owner={owner})")
        return fut
    
    def move_by_velocity_z_body_frame(self, vx_body: float, vy_body: float, z_target: float,
                                      yaw: float, duration: float = 0.1, tag: str = "", owner: str = "Unknown"):
        """
        🔥 BodyFrame速度控制：使用机体系速度，避免NED/机体系混淆
        
        优先使用AirSim的moveByVelocityZBodyFrameAsync，直接使用机体系速度
        
        Args:
            vx_body, vy_body: 机体系速度（m/s）
                - vx_body: 机头前方（正数向前）
                - vy_body: 机体右侧（正数向右）
            z_target: 目标高度（NED坐标系，向下为正）
            yaw: yaw角度（弧度），机头朝向
            duration: 持续时间（秒）
            tag: 指令来源标签（必须提供，用于追踪）
            owner: 控制租约所有者
        """
        assert tag, f"move_by_velocity_z_body_frame must have tag (vx_body={vx_body:.2f} vy_body={vy_body:.2f} z_target={z_target:.2f})"
        
        # 检查控制租约
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            current_owner = lease_mgr.get_current_owner() or "None(已过期)"
            logger.warning(f"  ⚠️ move_by_velocity_z_body_frame()被拒绝：{owner}没有控制租约（当前掌控权在: {current_owner}）")
            return None
        
        import airsim
        import math
        
        # Z被冻结检查
        z_target_clamped = clamp_z(owner, z_target)
        if z_target_clamped != z_target:
            logger.debug(f"  ⚠️ z_target被限制：{z_target:.3f} → {z_target_clamped:.3f}（Z被冻结）")
        
        yaw_mode = airsim.YawMode(is_rate=False, yaw_or_rate=math.degrees(yaw))
        
        logger.info(f"[cmdZ_BodyFrame] tag={tag} vx_body={vx_body:.2f} vy_body={vy_body:.2f} z_target={z_target_clamped:.3f} yaw={math.degrees(yaw):.1f}deg dur={duration:.2f}s owner={owner}")
        
        try:
            # 优先使用BodyFrame API
            fut = self._rpc(self.client.moveByVelocityZBodyFrameAsync,
                vx_body, vy_body, z_target_clamped, duration,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=yaw_mode
            )
            logger.debug(f"[api_call] moveByVelocityZBodyFrameAsync(vx_body={vx_body:.3f},vy_body={vy_body:.3f},z_target={z_target_clamped:.3f},dur={duration:.3f},yaw={math.degrees(yaw):.1f}deg,owner={owner})")
            return fut
        except AttributeError:
            # Fallback: 如果没有BodyFrame API，使用NED+旋转
            logger.warning("moveByVelocityZBodyFrameAsync不存在，fallback到NED+旋转")
            # 使用现有的move_by_velocity_z_with_yaw（需要先转换BodyFrame到NED）
            vx_ned = vx_body * math.cos(yaw) - vy_body * math.sin(yaw)
            vy_ned = vx_body * math.sin(yaw) + vy_body * math.cos(yaw)
            return self.move_by_velocity_z_with_yaw(vx_ned, vy_ned, z_target_clamped, yaw, duration, tag, owner)
    
    def move_by_velocity_z_body_frame_with_yaw_rate(self, vx_body: float, vy_body: float, z_target: float,
                                                    yaw_rate: float, duration: float = 0.1, tag: str = "", owner: str = "Unknown"):
        """
        🔥 BodyFrame速度控制（yaw_rate模式）：使用机体系速度，yaw用角速度
        
        防炸检查2：yaw_rate模式更稳，避免yaw抖动
        
        Args:
            vx_body, vy_body: 机体系速度（m/s）
            z_target: 目标高度（NED坐标系，向下为正）
            yaw_rate: yaw角速度（rad/s，正数顺时针）
            duration: 持续时间（秒）
            tag: 指令来源标签
            owner: 控制租约所有者
        """
        assert tag, f"move_by_velocity_z_body_frame_with_yaw_rate must have tag"
        
        # 检查控制租约
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            current_owner = lease_mgr.get_current_owner() or "None(已过期)"
            logger.warning(f"  ⚠️ move_by_velocity_z_body_frame_with_yaw_rate()被拒绝：{owner}没有控制租约（当前掌控权在: {current_owner}）")
            return None
        
        import airsim
        import math
        
        # Z被冻结检查
        z_target_clamped = clamp_z(owner, z_target)
        if z_target_clamped != z_target:
            logger.debug(f"  ⚠️ z_target被限制：{z_target:.3f} → {z_target_clamped:.3f}（Z被冻结）")
        
        # 🔥 防炸检查2：使用yaw_rate模式
        yaw_mode = airsim.YawMode(is_rate=True, yaw_or_rate=math.degrees(yaw_rate))
        
        logger.info(f"[cmdZ_BodyFrame_yawRate] tag={tag} vx_body={vx_body:.2f} vy_body={vy_body:.2f} z_target={z_target_clamped:.3f} yaw_rate={math.degrees(yaw_rate):.1f}deg/s dur={duration:.2f}s owner={owner}")
        
        try:
            # 优先使用BodyFrame API
            fut = self._rpc(self.client.moveByVelocityZBodyFrameAsync,
                vx_body, vy_body, z_target_clamped, duration,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=yaw_mode
            )
            logger.debug(f"[api_call] moveByVelocityZBodyFrameAsync(vx_body={vx_body:.3f},vy_body={vy_body:.3f},z_target={z_target_clamped:.3f},dur={duration:.3f},yaw_rate={math.degrees(yaw_rate):.1f}deg/s,owner={owner})")
            return fut
        except AttributeError:
            # Fallback: 如果没有BodyFrame API，使用NED+旋转
            logger.warning("moveByVelocityZBodyFrameAsync不存在，fallback到NED+旋转")
            # 计算目标yaw（从当前yaw + yaw_rate * duration）
            # 获取当前yaw（从multirotor state）
            try:
                state = self.client.getMultirotorState()
                if state:
                    current_yaw_rad = math.radians(state.kinematics_estimated.orientation.z_val)
                    target_yaw_rad = current_yaw_rad + yaw_rate * duration
                else:
                    target_yaw_rad = yaw_rate * duration
            except:
                target_yaw_rad = yaw_rate * duration
            
            # 使用现有的move_by_velocity_z_with_yaw（需要先转换BodyFrame到NED）
            vx_ned = vx_body * math.cos(target_yaw_rad) - vy_body * math.sin(target_yaw_rad)
            vy_ned = vx_body * math.sin(target_yaw_rad) + vy_body * math.cos(target_yaw_rad)
            return self.move_by_velocity_z_with_yaw(vx_ned, vy_ned, z_target_clamped, target_yaw_rad, duration, tag, owner)
    
    def move_by_velocity_z_with_yaw(self, vx: float, vy: float, z_target: float, 
                                    yaw: float, duration: float = 0.1, tag: str = "", owner: str = "Unknown"):
        """
        🔥 mini-zhold: 按速度移动，同时控制目标高度z_target和yaw（机头朝向）
        
        使用AirSim内置的moveByVelocityZAsync，让高度控制交给AirSim闭环，绕开vz不生效/掉高问题
        
        ⚠️ 注意：此方法使用NED坐标系速度，如果可能，优先使用move_by_velocity_z_body_frame
        
        Args:
            vx, vy: 水平速度分量（m/s，NED坐标系）
            z_target: 目标高度（NED坐标系，向下为正）
            yaw: yaw角度（弧度），机头朝向
            duration: 持续时间（秒）
            tag: 指令来源标签（必须提供，用于追踪）
        """
        # P0++: 强制所有velocity指令都必须带tag
        assert tag, f"move_by_velocity_z_with_yaw must have tag (vx={vx:.2f} vy={vy:.2f} z_target={z_target:.2f})"
        
        # 🔥 GPT建议：检查控制租约
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            current_owner = lease_mgr.get_current_owner() or "None(已过期)"
            logger.warning(f"  ⚠️ move_by_velocity_z_with_yaw()被拒绝：{owner}没有控制租约（当前掌控权在: {current_owner}）")
            return None
        
        import airsim
        import math
        # P0: 打印指令来源和参数（用于追踪高度异常降低问题）
        # 🔥 修复：yaw可能为None，需要处理
        yaw_deg = math.degrees(yaw) if yaw is not None else 0.0
        logger.info(f"[cmdZ] tag={tag} vx={vx:.2f} vy={vy:.2f} z_target={z_target:.3f} yaw={yaw_deg:.1f}deg dur={duration:.2f}s owner={owner}")
        
        # 🔥 GPT建议：如果Z被冻结，强制使用冻结值
        z_target_clamped = clamp_z(owner, z_target)
        if z_target_clamped != z_target:
            logger.debug(f"  ⚠️ z_target被限制：{z_target:.3f} → {z_target_clamped:.3f}（Z被冻结）")
        
        # 使用MaxDegreeOfFreedom允许独立控制x/y/z + yaw
        # 🔥 修复：yaw可能为None，需要处理
        yaw_deg_for_mode = math.degrees(yaw) if yaw is not None else 0.0
        yaw_mode = airsim.YawMode(is_rate=False, yaw_or_rate=yaw_deg_for_mode)
        
        # 调用moveByVelocityZAsync（如果存在），否则fallback到moveByVelocityAsync
        try:
            # 尝试使用moveByVelocityZAsync（AirSim可能支持）
            fut = self._rpc(self.client.moveByVelocityZAsync,
                vx, vy, z_target_clamped, duration,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=yaw_mode
            )
            logger.debug(f"[api_call] moveByVelocityZAsync(vx={vx:.3f},vy={vy:.3f},z_target={z_target_clamped:.3f},dur={duration:.3f},yaw={math.degrees(yaw):.1f}deg,owner={owner})")
        except AttributeError:
            # Fallback: 如果moveByVelocityZAsync不存在，使用moveByVelocityAsync
            # 但我们需要计算vz来达到z_target（这里用简单的P控制）
            current_pos = self.get_position()
            if current_pos is None:
                logger.warning(f"[cmdZ] cannot get position, fallback to vz=0")
                vz = 0.0
            else:
                z_current = current_pos[2]
                z_err = z_target_clamped - z_current
                kp_z = 2.0  # 比例系数
                vz = float(np.clip(kp_z * z_err, -0.6, 0.6))  # NED: z_target < z_current -> vz<0 上升
            
            fut = self._rpc(self.client.moveByVelocityAsync,
                vx, vy, vz, duration,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=yaw_mode
            )
            logger.debug(f"[api_call] moveByVelocityAsync(fallback) vx={vx:.3f},vy={vy:.3f},vz={vz:.3f},z_target={z_target_clamped:.3f},dur={duration:.3f},yaw={math.degrees(yaw):.1f}deg,owner={owner}")
        
        return fut
    
    def rotate_to_yaw(self, yaw_rad: float, timeout_sec: float = 2.0, margin_deg: float = 2.0, owner: str = "Unknown"):
        """
        🔥 Patch B: 专用旋转API，使用rotateToYawAsync明确旋转语义
        
        🔥 GPT建议：检查控制租约，所有运动命令都必须检查
        
        Args:
            yaw_rad: 目标yaw角度（弧度）
            timeout_sec: 旋转超时时间（秒）
            margin_deg: 旋转容差（度）
            owner: 调用者模块名（用于租约检查）
        
        Returns:
            Future对象（可通过join()等待完成）
        """
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            current_owner = lease_mgr.get_current_owner() or "None(已过期)"
            logger.warning(f"  ⚠️ rotate_to_yaw()被拒绝：{owner}没有控制租约（当前掌控权在: {current_owner}）")
            return None
        
        import airsim
        import math
        import time
        yaw_deg = math.degrees(yaw_rad)
        # rotateToYawAsync是"明确旋转"语义，比moveByVelocityAsync更可靠
        fut = self._rpc(self.client.rotateToYawAsync, yaw_deg, margin=margin_deg)
        if timeout_sec > 0:
            # 🔥 修复：Future.join()不接受参数，使用time.sleep()实现超时等待
            start_time = time.time()
            while time.time() - start_time < timeout_sec:
                try:
                    # 尝试非阻塞检查是否完成
                    if hasattr(fut, '_set_flag') and fut._set_flag:
                        break
                    time.sleep(0.1)  # 短暂等待后重试
                except:
                    # 如果无法检查状态，直接等待
                    time.sleep(0.1)
        return fut
    
    def set_camera_pose(self, camera_name: str, x: float, y: float, z: float, 
                       pitch: float, roll: float, yaw: float):
        """
        设置摄像头姿态（云台旋转）
        
        Args:
            camera_name: 摄像头名称（如"FrontRGB"）
            x, y, z: 摄像头位置（相对于无人机）
            pitch, roll, yaw: 摄像头姿态（度）
        """
        from airsim import Pose, Vector3r, Quaternionr
        import math
        
        # 将角度转换为弧度
        pitch_rad = math.radians(pitch)
        roll_rad = math.radians(roll)
        yaw_rad = math.radians(yaw)
        
        # 计算四元数（使用ZYX顺序：yaw-pitch-roll）
        cy = math.cos(yaw_rad * 0.5)
        sy = math.sin(yaw_rad * 0.5)
        cp = math.cos(pitch_rad * 0.5)
        sp = math.sin(pitch_rad * 0.5)
        cr = math.cos(roll_rad * 0.5)
        sr = math.sin(roll_rad * 0.5)
        
        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        
        pose = Pose(
            position_val=Vector3r(x, y, z),
            orientation_val=Quaternionr(w, x, y, z)
        )
        
        self._rpc(self.client.simSetCameraPose, camera_name, pose)
    
    def sim_set_vehicle_pose_ned(
        self,
        ned_x: float,
        ned_y: float,
        ned_z: float,
        yaw_deg: float = 0.0,
        ignore_collision: bool = True,
        owner: str = "Unknown",
    ) -> bool:
        """
        将多旋翼瞬移到指定 NED 位置与航向（用于评测集起点复位）。

        注意：需已持有该 owner 的控制租约（与 move_by_velocity 等一致）。
        """
        lease_mgr = get_control_lease_manager()
        if not lease_mgr.check(owner):
            logger.warning(
                f"  ⚠️ sim_set_vehicle_pose_ned()被拒绝：{owner}没有控制租约"
                f"（当前owner={lease_mgr.get_current_owner()}）"
            )
            return False
        from airsim import Pose, Vector3r, Quaternionr

        yaw_rad = math.radians(float(yaw_deg))
        half = yaw_rad * 0.5
        wq = math.cos(half)
        zq = math.sin(half)
        pose = Pose(
            position_val=Vector3r(float(ned_x), float(ned_y), float(ned_z)),
            orientation_val=Quaternionr(wq, 0.0, 0.0, zq),
        )
        self._rpc(self.client_state.simSetVehiclePose, pose, ignore_collision)
        return True
    
    def is_connected(self) -> bool:
        """检查是否连接"""
        return self._connected
    
    # 🔥 GPT建议：状态缓存机制（真实数据，不是默认值）
    def update_state_cache(self) -> bool:
        """
        更新状态缓存（使用client_state和_STATE_RPC_LOCK）
        
        🔥 修复：添加throttle和cooldown机制，避免RPC风暴
        
        Returns:
            bool: 是否成功更新
        """
        current_time = time.time()
        
        # 🔥 B.1: Throttle检查 - 避免高频调用
        if current_time - self._last_cache_update_ts < self._cache_throttle_interval:
            # 距离上次成功更新太近，跳过本次刷新
            return False
        
        # 🔥 B.2: Cooldown检查 - 如果最近失败过，直接跳过
        if self._last_cache_fail_ts > 0:
            time_since_fail = current_time - self._last_cache_fail_ts
            if time_since_fail < self._cache_cooldown_interval:
                # 还在cooldown期内，直接返回False（不尝试RPC）
                return False
            # cooldown期已过，清除失败标记
            self._last_cache_fail_ts = 0.0
        
        try:
            st = self._safe_rpc_state()
            if st is not None:
                self._state_cache = st
                self._state_cache_ts = current_time
                self._last_cache_update_ts = current_time  # 记录成功更新时间
                # 成功时清除失败标记
                self._last_cache_fail_ts = 0.0
                return True
            return False
        except Exception as e:
            # 🔥 A: 捕获所有异常，记录失败时间，返回False（不抛出）
            error_str = str(e)
            
            # 记录失败时间（用于cooldown）
            self._last_cache_fail_ts = current_time
            
            if "IOLoop" in error_str or "already running" in error_str:
                # 静默处理，不打印日志（StatePoller会频繁调用，避免刷屏）
                # 如果IOLoop死锁，会在下次成功时自动恢复
                return False
            elif "Existing exports" in error_str or "cannot be re-sized" in error_str or "re-sized" in error_str:
                # 🔥 A: 共享内存错误，记录失败时间，直接返回False（不抛出）
                # 这个错误通常是因为共享内存已经被其他进程/线程使用，继续尝试会导致更严重的问题
                logger.warning(f"⚠️ update_state_cache失败（共享内存错误）: {e}，进入cooldown期")
                return False
            # 其他错误才打印DEBUG日志
            logger.debug(f"update_state_cache失败: {e}")
            return False
    
    def get_cached_pose(self, max_age_s: float = 1.0) -> Optional[Tuple[float, float, float, float]]:
        """
        从缓存获取pose（真实数据，不是默认值）
        
        Args:
            max_age_s: 缓存最大年龄（秒），超过此值返回None
        
        Returns:
            (x, y, z, yaw) 或 None
            - x, y, z: NED坐标系位置
            - yaw: 弧度
        """
        if self._state_cache is None:
            return None
        if time.time() - self._state_cache_ts > max_age_s:
            return None
        
        try:
            pos = self._state_cache.kinematics_estimated.position
            ori = self._state_cache.kinematics_estimated.orientation
            # AirSim 官方：to_eularian_angles 返回 (roll, pitch, yaw) 弧度
            roll, pitch, yaw = airsim.to_eularian_angles(ori)
            return (pos.x_val, pos.y_val, pos.z_val, yaw)
        except Exception as e:
            logger.debug(f"get_cached_pose解析失败: {e}")
            return None
    
    def start_state_poller(self, hz: float = 5.0):
        """
        🔥 GPT建议：启动StatePoller线程（驱动cache的唯一线程）
        
        🔥 P0-3修复：默认频率从20Hz降到5Hz，避免与控制线程抢RPC
        
        Args:
            hz: 状态更新频率（Hz，默认5Hz，推荐2~5Hz）
        """
        import threading
        
        if hasattr(self, "_poller_thread") and self._poller_thread and self._poller_thread.is_alive():
            logger.warning("  ⚠️ StatePoller已经在运行")
            return
        
        self._poller_stop = False
        
        def _loop():
            period = 1.0 / max(hz, 1.0)
            logger.info(f"🔄 StatePoller启动：频率={hz:.1f}Hz，周期={period:.3f}s")
            while not self._poller_stop:
                ok = self.update_state_cache()
                # 🔥 关键：一旦成功读到真实状态，就允许"从死锁标志里恢复"
                if ok:
                    self._ioloop_deadlocked = False
                time.sleep(period)
            logger.info("🔄 StatePoller停止")
        
        self._poller_thread = threading.Thread(target=_loop, daemon=True)
        self._poller_thread.start()
        logger.info(f"✅ StatePoller已启动（频率={hz:.1f}Hz）")
    
    def stop_state_poller(self):
        """停止StatePoller线程"""
        self._poller_stop = True
        t = getattr(self, "_poller_thread", None)
        if t:
            start = time.monotonic()
            while t.is_alive() and (time.monotonic() - start) < 1.0:
                time.sleep(0.05)
    
    def disconnect(self):
        """断开连接"""
        # 停止StatePoller
        self.stop_state_poller()
        
        try:
            self._rpc(self.client.armDisarm, False)
            self._rpc(self.client.enableApiControl, False)
        except:
            pass
        self._connected = False

