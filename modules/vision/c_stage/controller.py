"""
C阶段控制器

应用修补点：
- 修补点1：Yaw单位统一（rad对外，deg对内）
- 修补点2：高度基准明确（相对起飞点）
- 修补点6：moveByVelocityZAsync返回None（fire-and-forget）
- P0-3：封装NED符号（ascend/descend）
- P0-6：阶段级lease管理
"""

import math
import time
from typing import Optional, Tuple

from api.airsim_api import safe_wait_future
from utils.logger import get_logger
logger = get_logger()


class CStageController:
    """C阶段控制接口（统一封装API调用）"""
    
    def __init__(self, api, owner: str = "CStage", lease_ttl_s: float = 300.0):
        """
        Args:
            api: AirSimAPI实例
            owner: 控制租约owner（P0-6：阶段级lease）
            lease_ttl_s: lease TTL（秒）
        """
        self.api = api
        self.owner = owner
        self.lease_ttl_s = lease_ttl_s
        self.lease_expiry: Optional[float] = None
        self.takeoff_pos: Optional[Tuple[float, float, float]] = None  # 修补点2：起飞点位置
    
    def acquire_lease(self) -> bool:
        """
        获取lease（P0-6：阶段级lease）
        
        Returns:
            bool: 是否成功获取租约
        """
        from modules.control.control_lease import acquire_lease
        success = acquire_lease(self.owner, ttl=self.lease_ttl_s)
        if success:
            self.lease_expiry = time.monotonic() + self.lease_ttl_s
            logger.info(f"✓ C阶段lease已获取（owner={self.owner}, ttl={self.lease_ttl_s}s）")
        else:
            # 🔥 修复：如果获取失败，不设置lease_expiry
            logger.warning(f"⚠️ C阶段lease获取失败（owner={self.owner}），当前租约可能被其他模块占用")
        return success
    
    def renew_lease(self) -> None:
        """续租心跳（修补点7：每30s renew）"""
        if self.lease_expiry is None:
            return
        from modules.control.control_lease import acquire_lease
        acquire_lease(self.owner, ttl=self.lease_ttl_s)
        self.lease_expiry = time.monotonic() + self.lease_ttl_s
        logger.debug(f"✓ C阶段lease已续租（owner={self.owner}）")
    
    def release_lease(self) -> None:
        """释放lease"""
        from modules.control.control_lease import release_lease
        release_lease(self.owner)
        self.lease_expiry = None
        logger.info(f"✓ C阶段lease已释放（owner={self.owner}）")
    
    def record_takeoff_position(self) -> None:
        """
        记录起飞点位置（进入C阶段时调用）
        
        修补点2：明确高度基准
        """
        # 🔥 关键修复：优先使用缓存获取位置，避免IOLoop死锁
        pose = self.api.get_cached_pose(max_age_s=0.5)
        if pose is None:
            # 缓存为空或过期，等待StatePoller更新（不手动刷新，避免共享内存错误）
            logger.debug(f"  ⚠️ 缓存为空，等待StatePoller更新（不手动刷新）")
            time.sleep(0.2)  # 短暂等待StatePoller更新
            pose = self.api.get_cached_pose(max_age_s=0.5)
        
        if pose:
            self.takeoff_pos = tuple(pose)
            logger.debug(f"✓ 起飞点位置已记录（从缓存）: {self.takeoff_pos}")
        else:
            # 缓存也失败，尝试直接获取（但可能失败）
            pos = self.api.get_position()
            if pos:
                self.takeoff_pos = pos
                logger.debug(f"✓ 起飞点位置已记录（直接获取）: {self.takeoff_pos}")
            else:
                logger.warning("⚠️ 无法获取起飞点位置（IOLoop死锁），使用默认值或后续重试")
                # 🔥 关键修复：如果无法获取位置，使用一个合理的默认值（基于当前缓存或估计）
                # 尝试从stale cache获取
                try:
                    stale_pose = self.api.get_cached_pose(max_age_s=10.0)  # 放宽到10秒
                    if stale_pose:
                        self.takeoff_pos = tuple(stale_pose)
                        logger.warning(f"⚠️ 使用stale cache作为起飞点位置: {self.takeoff_pos}")
                except:
                    pass
    
    # 修补点1：Yaw单位统一（rad对外，deg对内）
    def rotate_to_yaw_rad(self, yaw_rad: float, timeout: float = 2.0) -> None:
        """
        旋转到指定yaw角度（仅用于C1，C2禁止使用）
        
        修补点1：统一用rad，内部转换为deg
        
        ⚠️ 注意：C2阶段禁止使用此方法，改用move_by_velocity_z_with_yaw
        """
        yaw_deg = math.degrees(yaw_rad)  # 转换为度
        # 使用AirSimAPI的rotate_to_yaw方法（如果存在）
        if hasattr(self.api, 'rotate_to_yaw'):
            self.api.rotate_to_yaw(yaw_deg, timeout_sec=timeout, owner=self.owner)
        elif hasattr(self.api, 'rotateToYawAsync'):
            # 如果没有rotate_to_yaw，使用rotateToYawAsync
            future = self.api.rotateToYawAsync(yaw_deg, timeout_sec=timeout, vehicle_name=getattr(self.api, 'vehicle_name', ''))
            if future:
                safe_wait_future(future, timeout_sec=timeout)
        else:
            # Mock API的情况
            if hasattr(self.api, 'rotate_to_yaw'):
                self.api.rotate_to_yaw(yaw_deg, timeout)
    
    def move_by_velocity_z_body_frame(
        self,
        vx_body: float,
        vy_body: float,
        z_target_ned: float,
        yaw_rad: float,
        duration: float = 0.1,
    ) -> None:
        """
        发送BodyFrame速度命令（带z目标高度和yaw）
        
        🔥 优先使用BodyFrame，避免NED/机体系混淆
        
        Args:
            vx_body, vy_body: 机体系速度（m/s）
                - vx_body: 机头前方（正数向前）
                - vy_body: 机体右侧（正数向右）
            z_target_ned: 目标高度（NED坐标系，负数表示高度）
            yaw_rad: 目标yaw角度（弧度）
            duration: 持续时间（秒）
        
        Returns:
            None - fire-and-forget，不等待完成
        """
        # 命令心跳日志
        import time
        now = time.monotonic()
        if not hasattr(self, '_last_cmd_log_ts') or now - self._last_cmd_log_ts >= 1.0 or abs(vx_body) + abs(vy_body) > 0.1:
            yaw_deg = math.degrees(yaw_rad) if yaw_rad is not None else 0.0
            logger.info(f"[CMD_BodyFrame] owner={self.owner} vx_body={vx_body:.3f} vy_body={vy_body:.3f} z={z_target_ned:.2f} yaw={yaw_deg:.1f}deg dur={duration:.2f}")
            self._last_cmd_log_ts = now
        
        # 优先使用BodyFrame API
        if hasattr(self.api, 'move_by_velocity_z_body_frame'):
            tag = f"CStage_{self.owner}"
            self.api.move_by_velocity_z_body_frame(
                vx_body=vx_body, vy_body=vy_body, z_target=z_target_ned, yaw=yaw_rad,
                duration=duration, tag=tag, owner=self.owner
            )
        else:
            # Fallback: 使用NED+旋转（math已在文件顶部导入）
            vx_ned = vx_body * math.cos(yaw_rad) - vy_body * math.sin(yaw_rad)
            vy_ned = vx_body * math.sin(yaw_rad) + vy_body * math.cos(yaw_rad)
            self.move_by_velocity_z_with_yaw(vx_ned, vy_ned, z_target_ned, yaw_rad, duration)
        
        return None
    
    def move_by_velocity_z_body_frame_with_yaw_rate(
        self,
        vx_body: float,
        vy_body: float,
        z_target_ned: float,
        yaw_rate_radps: float,
        duration: float = 0.1,
    ) -> None:
        """
        发送BodyFrame速度命令（带z目标高度和yaw_rate）
        
        🔥 防炸检查2：使用yaw_rate模式（更稳，避免yaw抖动）
        
        Args:
            vx_body, vy_body: 机体系速度（m/s）
            z_target_ned: 目标高度（NED坐标系，负数表示高度）
            yaw_rate_radps: yaw角速度（rad/s，正数顺时针）
            duration: 持续时间（秒）
        """
        # 命令心跳日志
        import time
        now = time.monotonic()
        if not hasattr(self, '_last_cmd_log_ts') or now - self._last_cmd_log_ts >= 1.0 or abs(vx_body) + abs(vy_body) > 0.1:
            yaw_rate_degps = math.degrees(yaw_rate_radps) if yaw_rate_radps is not None else 0.0
            logger.info(f"[CMD_BodyFrame_yawRate] owner={self.owner} vx_body={vx_body:.3f} vy_body={vy_body:.3f} z={z_target_ned:.2f} yaw_rate={yaw_rate_degps:.1f}deg/s dur={duration:.2f}")
            self._last_cmd_log_ts = now
        
        # 优先使用BodyFrame API（带yaw_rate）
        if hasattr(self.api, 'move_by_velocity_z_body_frame_with_yaw_rate'):
            tag = f"CStage_{self.owner}"
            self.api.move_by_velocity_z_body_frame_with_yaw_rate(
                vx_body=vx_body, vy_body=vy_body, z_target=z_target_ned, yaw_rate=yaw_rate_radps,
                duration=duration, tag=tag, owner=self.owner
            )
        else:
            # Fallback: 使用绝对yaw（计算目标yaw）
            current_yaw_rad = self.get_body_yaw_rad()
            target_yaw_rad = current_yaw_rad + yaw_rate_radps * duration
            self.move_by_velocity_z_body_frame(vx_body, vy_body, z_target_ned, target_yaw_rad, duration)
        
        return None
    
    # 修补点1 + 修补点6：moveByVelocityZAsync返回None
    def move_by_velocity_z_with_yaw(
        self,
        vx: float,
        vy: float,
        z_target_ned: float,
        yaw_rad: float,
        duration: float = 0.1,
    ) -> None:
        """
        发送速度命令（带z目标高度和yaw，用于C2软实时扫描）
        
        ⚠️ 注意：此方法使用NED坐标系速度，如果可能，优先使用move_by_velocity_z_body_frame
        
        修补点1：yaw输入弧度，内部转换为度
        修补点6：返回None（fire-and-forget），不阻塞
        
        Args:
            vx, vy: 水平速度（m/s，NED坐标系）
            z_target_ned: 目标高度（NED坐标系，负数表示高度）
            yaw_rad: 目标yaw角度（弧度）
            duration: 持续时间（秒）
        
        Returns:
            None - fire-and-forget，不等待完成
        """
        # 🔥 命令心跳日志（每秒一次，或当vx/vy非零时）
        import time
        now = time.monotonic()
        if not hasattr(self, '_last_cmd_log_ts') or now - self._last_cmd_log_ts >= 1.0 or abs(vx) + abs(vy) > 0.1:
            yaw_deg = math.degrees(yaw_rad) if yaw_rad is not None else 0.0
            logger.info(f"[CMD] owner={self.owner} vx={vx:.3f} vy={vy:.3f} z={z_target_ned:.2f} yaw={yaw_deg:.1f}deg dur={duration:.2f}")
            self._last_cmd_log_ts = now
        
        # 修补点6：返回None（fire-and-forget），不阻塞
        # 使用AirSimAPI的move_by_velocity_z_with_yaw方法（如果存在）
        if hasattr(self.api, 'move_by_velocity_z_with_yaw'):
            # AirSimAPI的方法接受yaw_rad（弧度）和tag参数
            tag = f"CStage_{self.owner}"  # 生成tag
            self.api.move_by_velocity_z_with_yaw(
                vx=vx, vy=vy, z_target=z_target_ned, yaw=yaw_rad,
                duration=duration, tag=tag, owner=self.owner
            )
        elif hasattr(self.api, 'moveByVelocityZAsync'):
            # 直接调用moveByVelocityZAsync（需要度）
            import airsim
            yaw_deg = math.degrees(yaw_rad)  # 修补点1：转换为度
            self.api.moveByVelocityZAsync(
                vx=vx, vy=vy, z=z_target_ned, duration=duration,
                yaw_mode=airsim.YawMode(True, yaw_deg),
                vehicle_name=self.api.vehicle_name if hasattr(self.api, 'vehicle_name') else ""
            )
        else:
            # Mock API的情况
            if hasattr(self.api, 'move_by_velocity_z_with_yaw'):
                yaw_deg = math.degrees(yaw_rad)
                self.api.move_by_velocity_z_with_yaw(vx, vy, z_target_ned, yaw_deg, duration)
        
        return None  # fire-and-forget
    
    # P0-3：封装NED符号
    def ascend(self, rate_mps: float, duration: float = 0.1) -> None:
        """
        上升（封装NED符号）
        
        P0-3：避免NED符号错误
        
        Args:
            rate_mps: 上升速度（m/s，正数）
            duration: 持续时间（秒）
        """
        vz_ned = -abs(rate_mps)  # NED坐标系：z向下为正，上升需要负vz
        pos = self.get_position_ned()
        if pos:
            _, _, z = pos
            z_target = z + vz_ned * duration
            self.move_by_velocity_z_with_yaw(0.0, 0.0, z_target, self.get_body_yaw_rad(), duration)
    
    def descend(self, rate_mps: float, duration: float = 0.1) -> None:
        """
        下降（封装NED符号）
        
        P0-3：避免NED符号错误
        
        Args:
            rate_mps: 下降速度（m/s，正数）
            duration: 持续时间（秒）
        """
        vz_ned = abs(rate_mps)  # NED坐标系：z向下为正，下降需要正vz
        pos = self.get_position_ned()
        if pos:
            _, _, z = pos
            z_target = z + vz_ned * duration
            self.move_by_velocity_z_with_yaw(0.0, 0.0, z_target, self.get_body_yaw_rad(), duration)
    
    def hover(self, duration: float = 0.1) -> None:
        """悬停（零速度）"""
        pos = self.get_position_ned()
        if pos:
            _, _, z = pos
            self.move_by_velocity_z_with_yaw(0.0, 0.0, z, self.get_body_yaw_rad(), duration)
    
    def get_position_ned(self) -> Optional[Tuple[float, float, float]]:
        """
        获取当前位置（NED坐标系）
        
        🔥 关键修复：优先使用缓存，避免IOLoop死锁
        """
        # 优先使用缓存
        pose = self.api.get_cached_pose(max_age_s=0.5)
        if pose:
            # 🔥 修复：get_cached_pose返回(x, y, z, yaw)，只取前3个值
            return (pose[0], pose[1], pose[2])
        
        # 缓存为空或过期，等待StatePoller更新（不手动刷新，避免共享内存错误）
        logger.debug(f"  ⚠️ 缓存为空，等待StatePoller更新（不手动刷新）")
        time.sleep(0.2)  # 短暂等待StatePoller更新
        pose = self.api.get_cached_pose(max_age_s=0.5)
        if pose:
            # 🔥 修复：get_cached_pose返回(x, y, z, yaw)，只取前3个值
            return (pose[0], pose[1], pose[2])
        
        # 缓存也失败，尝试直接获取（但可能失败）
        return self.api.get_position()
    
    # 修补点2：高度基准明确（相对起飞点）
    def get_height_agl(self) -> Optional[float]:
        """
        获取相对起飞点高度（AGL - Above Ground Level）
        
        修补点2：明确高度基准（相对起飞点，不是绝对NED）
        
        Returns:
            height_agl: float - 相对起飞点的高度（m，正数表示高度）
        """
        # 🔥 关键修复：优先使用缓存获取位置，避免IOLoop死锁
        pose = self.api.get_cached_pose(max_age_s=0.5)
        if pose is None:
            # 缓存为空或过期，等待StatePoller更新（不手动刷新，避免共享内存错误）
            logger.debug(f"  ⚠️ get_height_agl缓存为空，等待StatePoller更新（不手动刷新）")
            time.sleep(0.2)  # 短暂等待StatePoller更新
            pose = self.api.get_cached_pose(max_age_s=0.5)
        
        if pose:
            pos = tuple(pose)
        else:
            # 缓存也失败，尝试直接获取（但可能失败）
            pos = self.get_position_ned()
        
        if not pos:
            return None
        
        # 🔥 关键修复：如果takeoff_pos未设置，使用当前位置作为takeoff_pos（fallback）
        # 但只在第一次调用时设置，避免后续覆盖已正确设置的takeoff_pos
        if not self.takeoff_pos:
            logger.warning(f"⚠️ takeoff_pos未设置，使用当前位置作为起飞点（fallback）: {pos}")
            self.takeoff_pos = pos
        else:
            # takeoff_pos已设置，验证当前位置是否合理
            # 如果当前位置和takeoff_pos差异过大（>50m），可能是位置获取错误
            pos_diff = math.sqrt(
                (pos[0] - self.takeoff_pos[0])**2 + 
                (pos[1] - self.takeoff_pos[1])**2
            )
            if pos_diff > 50.0:
                logger.warning(f"⚠️ 当前位置与起飞点差异过大（{pos_diff:.2f}m），可能位置获取错误")
        
        # 相对起飞点高度 = -(当前z - 起飞点z)
        height_agl = -(pos[2] - self.takeoff_pos[2])
        
        # 🔥 调试日志：如果高度异常（<0或>100m），记录详细信息
        if height_agl < 0 or height_agl > 100:
            logger.warning(
                f"⚠️ get_height_agl()返回异常值: height_agl={height_agl:.2f}m, "
                f"current_z={pos[2]:.2f}, takeoff_z={self.takeoff_pos[2]:.2f}"
            )
        
        return height_agl
    
    def get_height_agl_safe(self) -> Optional[float]:
        """
        获取安全高度（AGL，不依赖takeoff_pos）
        
        🔥 Part 3: 使用 -pos.z 直接计算高度，避免takeoff_pos记录时机错误
        
        Returns:
            height_agl_safe: float - 高度（m，正数表示高度），基于NED z坐标
        """
        pos = self.get_position_ned()
        if not pos:
            return None
        
        height_agl_safe = -pos[2]  # NED坐标系，z为负值，取负得到高度
        logger.debug(f"[C:height] get_height_agl_safe: pos.z={pos[2]:.2f}, height_agl_safe={height_agl_safe:.2f}m")
        return height_agl_safe
    
    # 修补点1：统一用rad
    def get_body_yaw_rad(self) -> float:
        """获取当前yaw（弧度），总是返回一个数值（不会返回None）"""
        # 如果API有get_yaw_rad方法（Mock API优先）
        if hasattr(self.api, 'get_yaw_rad'):
            yaw = self.api.get_yaw_rad()
            if yaw is not None:
                return float(yaw)
        
        # 尝试从orientation获取
        ori = self.api.get_orientation()
        if ori:
            try:
                from utils.quaternion_utils import quaternion_to_yaw
                yaw = quaternion_to_yaw(ori[0], ori[1], ori[2], ori[3], degrees=False)
                if yaw is not None:
                    return float(yaw)
            except Exception:
                pass
        
        # 默认返回0.0
        return 0.0
    
    def get_rgb_image(self, camera: str):
        """
        获取RGB图像
        
        Args:
            camera: 视角名称 ('front', 'left', 'right', 'downward', 'back')
        
        Returns:
            image: RGB图像 (HxWx3) 或 None
        """
        # 使用get_all_rgb_images获取所有视角，然后提取对应的视角
        all_images = self.api.get_all_rgb_images()
        if not all_images:
            return None
        
        # 映射视角名称（C阶段使用小写，AirSim可能使用不同格式）
        view_map = {
            'front': 'front',
            'left': 'left',
            'right': 'right',
            'downward': 'downward',
            'back': 'back'
        }
        
        # 尝试直接匹配
        if camera in all_images:
            return all_images[camera]
        
        # 尝试映射后的名称
        mapped_name = view_map.get(camera.lower(), camera.lower())
        if mapped_name in all_images:
            return all_images[mapped_name]
        
        # 如果还是找不到，尝试所有可能的键（大小写不敏感）
        camera_lower = camera.lower()
        for key, value in all_images.items():
            if key.lower() == camera_lower:
                return value
        
        return None
    
    def take_photo(self, camera: str) -> str:
        """拍照并保存（同时保存.npy和.jpg格式）"""
        from pathlib import Path
        import numpy as np
        import cv2
        
        img = self.get_rgb_image(camera)
        if img is None:
            logger.warning(f"无法获取{camera}相机图像")
            return None
        
        output_dir = Path("output")
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time() * 1000)
        
        # 保存.npy格式（原始数据）
        npy_path = output_dir / f"inspection_{camera}_{timestamp}.npy"
        np.save(npy_path, img)
        
        # 🔥 新增：保存.jpg格式（便于查看）
        jpg_path = output_dir / f"inspection_{camera}_{timestamp}.jpg"
        # 转换为BGR格式（OpenCV使用BGR）
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(jpg_path), img_bgr)
        logger.info(f"✓ 照片已保存：{jpg_path}（同时保存.npy格式：{npy_path}）")
        
        # 返回.jpg路径（便于查看）
        return str(jpg_path)
        return str(path)
