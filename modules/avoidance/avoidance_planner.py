import sys
from pathlib import Path
from typing import Tuple, Dict, Optional
import numpy as np
import time
import threading
import traceback


def add_path(path: Path):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def safe_import(module_path: str, class_name: str):
    try:
        module = __import__(module_path, fromlist=[class_name])
        return getattr(module, class_name)
    except Exception:
        import importlib
        module = importlib.import_module(module_path)
        return getattr(module, class_name)


project_root = Path(__file__).parent.parent.parent
add_path(project_root)

# 已删除：OccupancyMap 和 BaseAvoidancePlanner 的导入
# 原因：不再使用旧代码目录 drone_obstacle_avoidance/src/ 中的代码
# 当前使用 modules/planning/ 中的规划模块

from api.airsim_api import AirSimAPI
from modules.avoidance.sensor_cache import SensorCache
from modules.avoidance.collision_detector import CollisionDetector
from modules.avoidance.safety_filter import SafetyFilter
from modules.avoidance.replan_trigger import ReplanTrigger
from modules.avoidance.path_tracker import PathTracker
from modules.avoidance.fallback_handler import FallbackHandler
from modules.avoidance.deadlock_handler import DeadlockHandler
from modules.avoidance.climb_manager import ClimbManager
from modules.avoidance.sensor_processor import SensorProcessor
from modules.avoidance.trajectory_logger import TrajectoryLogger
from modules.avoidance.replan_handler import ReplanHandler
from modules.avoidance.minimal_avoidance import MinimalAvoidance, MinimalAvoidanceOptimized
from modules.avoidance.hierarchical_navigator import HierarchicalNavigator
from utils.coordinate_utils import get_height_from_position, normalize_position, is_position_valid

try:
    from modules.planning.astar_planner import AStarPlanner3D
    from modules.planning.grid_mapper import GridMapper
    from modules.planning.apf_planner import APFPlanner
    ASTAR_AVAILABLE = True
    APF_AVAILABLE = True
except Exception:
    AStarPlanner3D = None
    GridMapper = None
    APFPlanner = None
    ASTAR_AVAILABLE = False
    APF_AVAILABLE = False

try:
    from modules.planning.local_grid import LocalGrid
    from modules.planning.dwa_planner import DWAPlanner
    HYBRID_AVAILABLE = True
except Exception:
    LocalGrid = None
    DWAPlanner = None
    HYBRID_AVAILABLE = False


class AvoidancePlanner:
    def __init__(self, api: AirSimAPI, config: Dict):
        self.api = api
        self.config = config
        self._velocity_lock = threading.Lock()

        sensor_update_rate = config.get('avoidance', {}).get('sensor_update_rate', 10.0)
        self.sensor_cache = SensorCache(api, update_rate=sensor_update_rate)
        self.sensor_cache_started = False

        self.current_goal: Optional[Tuple[float, float, float]] = None
        self._last_position = None

        if ASTAR_AVAILABLE:
            grid_resolution = config.get('avoidance', {}).get('grid_resolution', 1.0)
            self.astar_planner = AStarPlanner3D(grid_resolution=grid_resolution)
            self.grid_mapper = GridMapper(grid_resolution=grid_resolution)
        else:
            self.astar_planner = None
            self.grid_mapper = None

        # 默认使用新的分层导航系统（效果最好）
        self.use_hierarchical = config.get('avoidance', {}).get('use_hierarchical', True)
        self.use_minimal = config.get('avoidance', {}).get('use_minimal', False)
        
        # 保留旧模式选项（已废弃，不推荐使用）
        self.use_hybrid = config.get('avoidance', {}).get('use_hybrid', False)
        self.use_apf = config.get('avoidance', {}).get('use_apf', False)
        self.use_astar = config.get('avoidance', {}).get('use_astar', False)

        avoidance_cfg = config.get('avoidance', {})
        
        # 初始化APF规划器（如果可用且启用）
        if APF_AVAILABLE and self.use_apf:
            self.apf_planner = APFPlanner(
                k_attr=avoidance_cfg.get('k_attr', 1.5),
                k_rep=avoidance_cfg.get('k_rep', 2.0),
                repulsive_range=avoidance_cfg.get('repulsive_range', 4.5),
                safe_altitude=avoidance_cfg.get('safe_altitude', 10.0),
                max_altitude=avoidance_cfg.get('max_altitude', 20.0),
                lock_height=avoidance_cfg.get('lock_height', True),
                vertical_avoidance_speed=avoidance_cfg.get('vertical_avoidance_speed', 0.8),
                filter_alpha=avoidance_cfg.get('filter_alpha', 0.5),
                n_power=float(avoidance_cfg.get('apf_n_power', 2.0)),
                apf_safe_distance=avoidance_cfg.get('apf_safe_distance'),
                apf_d_min=float(avoidance_cfg.get('apf_d_min', 0.05)),
            )
        else:
            self.apf_planner = None
        
        # 保留配置参数（用于兼容性）
        self.k_attr = avoidance_cfg.get('k_attr', 1.5)
        self.k_rep = avoidance_cfg.get('k_rep', 2.0)
        self.repulsive_range = avoidance_cfg.get('repulsive_range', 4.5)
        self.z_limit = avoidance_cfg.get('z_limit', 3.0)

        self.safe_altitude = avoidance_cfg.get('safe_altitude', 5.0)
        self.max_altitude = avoidance_cfg.get('max_altitude', 10.0)
        self.lock_height = avoidance_cfg.get('lock_height', True)
        self.ceiling_check_threshold = avoidance_cfg.get('ceiling_check_threshold', 3.0)
        self.min_clearance = avoidance_cfg.get('min_clearance', 0.5)
        self.safe_clearance = avoidance_cfg.get('safe_clearance', 0.3)
        self.water_level = avoidance_cfg.get('water_level', None)
        self.water_safety_height = avoidance_cfg.get('water_safety_height', 0.5)
        self.use_stairs_filter = avoidance_cfg.get('use_stairs_filter', False)
        self.ground_filter_alpha = avoidance_cfg.get('ground_filter_alpha', 0.2)
        self.vz_max = avoidance_cfg.get('vz_max', 0.6)
        self.filtered_ground_z = None
        
        # 立即碰撞检测参数（防撞树）
        self.enable_immediate_collision_check = avoidance_cfg.get('enable_immediate_collision_check', True)
        self.immediate_check_min_distance = avoidance_cfg.get('immediate_check_min_distance', 1.9)
        self.immediate_check_max_distance = avoidance_cfg.get('immediate_check_max_distance', 3.0)
        self.immediate_check_horizontal_threshold = avoidance_cfg.get('immediate_check_horizontal_threshold', 1.5)
        self.immediate_check_min_points = avoidance_cfg.get('immediate_check_min_points', 5)
        
        # 扇区避障参数
        self.sector_bins = avoidance_cfg.get('sector_bins', 12)  # 12个扇区，每个30度
        self.avoidance_blend_weight = avoidance_cfg.get('avoidance_blend_weight', 0.35)  # 避障权重35%
        self.vertical_avoidance_speed = avoidance_cfg.get('vertical_avoidance_speed', 0.8)  # 垂直避障速度

        # 启用Hybrid模式（A* + DWA）
        if HYBRID_AVAILABLE and (self.use_hybrid or avoidance_cfg.get('use_hybrid', False)):
            # Hybrid模式初始化（已禁用，专注于APF）
            local_grid_res = avoidance_cfg.get('local_grid_resolution', 0.3)
            lookahead_dist = avoidance_cfg.get('lookahead_distance', 6.0)
            self.local_grid = LocalGrid(grid_resolution=local_grid_res, lookahead_distance=lookahead_dist)
            dwa_max_speed = avoidance_cfg.get('dwa_max_speed', 2.0)
            self.dwa_planner = DWAPlanner(
                max_speed=dwa_max_speed,
                max_accel=avoidance_cfg.get('max_accel', 2.0),
                prediction_time=avoidance_cfg.get('dwa_prediction_time', 0.6),
                prediction_dt=avoidance_cfg.get('dwa_prediction_dt', 0.05),
                lookahead_distance=lookahead_dist,
                candidate_angles=avoidance_cfg.get('dwa_candidate_angles', None),
                candidate_speeds=avoidance_cfg.get('dwa_candidate_speeds', None),
                collision_radius=avoidance_cfg.get('dwa_collision_radius', 0.35),
                min_safe_distance=avoidance_cfg.get('dwa_min_safe_distance', 0.12)
            )
        else:
            self.local_grid = None
            self.dwa_planner = None

        self.local_loop_freq = 10.0
        self.global_replan_freq = 0.5
        self.last_global_replan_time = 0.0
        self.global_path = None
        self.global_path_index = 0
        
        # 重规划相关参数
        self.replan_cooldown = avoidance_cfg.get('replan_cooldown', 2.0)  # 两次重规划最小间隔 (s)
        self.last_replan_ts = 0.0
        self.max_replan_attempts = avoidance_cfg.get('max_replan_attempts', 3)
        self.replan_timeout = avoidance_cfg.get('replan_timeout', 1.0)    # A* 超时（s）
        self.replan_search_radius = avoidance_cfg.get('replan_search_radius', 8.0)  # 局部建图半径（m）
        self.replan_min_front_points = avoidance_cfg.get('replan_min_front_points', 6)  # 用于触发重规划的点数阈值
        self.following_global_path = False  # 是否正在跟随全局路径
        self._climbing_active = False  # 是否正在执行上升动作
        self._climb_end_time = 0.0  # 上升动作结束时间

        self._initial_height = None
        self._filter_alpha = avoidance_cfg.get('filter_alpha', 0.7)  # 🔥 提高到0.7，与simple版本一致，更平滑
        self._prev_velocity_cmd = np.array([0.0, 0.0, 0.0])
        self._prev_velocity_apf = np.array([0.0, 0.0, 0.0])
        self.deadlock_counter = 0
        self.deadlock_speed_threshold = avoidance_cfg.get('deadlock_speed_threshold', 0.05)
        self.deadlock_duration_threshold = avoidance_cfg.get('deadlock_duration_threshold', 40)
        self._last_grid = None
        self._last_grid_origin = None
        
        # 避障冷却机制（避免连续触发）
        self.last_avoidance_time = 0
        self.avoidance_cooldown = 1.0  # 避障冷却时间（秒）
        
        # ========== 初始化模块化组件 ==========
        self.collision_detector = CollisionDetector(avoidance_cfg)
        self.safety_filter = SafetyFilter(avoidance_cfg)
        self.replan_trigger = ReplanTrigger(avoidance_cfg, self.astar_planner, self.grid_mapper)
        
        # 路径跟踪器需要velocity_applier回调
        def velocity_applier(v_cmd, duration=0.1):
            self._apply_velocity(v_cmd, duration)
        
        self.path_tracker = PathTracker(self.apf_planner, self.safety_filter, velocity_applier)
        self.fallback_handler = FallbackHandler(avoidance_cfg)
        
        # 新增模块
        self.deadlock_handler = DeadlockHandler(avoidance_cfg)
        self.climb_manager = ClimbManager(avoidance_cfg)
        self.trajectory_logger = TrajectoryLogger()
        
        # 传感器处理器（需要延迟初始化，因为需要normalize_pos方法）
        self.sensor_processor = None  # 将在_move_to_goal_with_apf中初始化
        
        # 重规划处理器（需要延迟初始化，因为依赖其他模块）
        self.replan_handler = None  # 将在_move_to_goal_with_apf中初始化
        
        # 初始化新的避障系统（默认使用，效果最好）
        minimal_config = {
            'lookahead_distance': avoidance_cfg.get('lookahead_distance', 12.0),
            'max_speed': avoidance_cfg.get('max_speed', 3.5),
            'apf_repulsive_range': avoidance_cfg.get('apf_repulsive_range', 4.0),
            'apf_k_attr': avoidance_cfg.get('apf_k_attr', 3.5),
            'apf_k_rep': avoidance_cfg.get('apf_k_rep', 3.0),
            'obstacle_avoidance_height_boost': avoidance_cfg.get('obstacle_avoidance_height_boost', 2.0),
            'safe_height': avoidance_cfg.get('safe_height', 5.0),
        }
        # 使用优化版 MinimalAvoidanceOptimized（KNN过滤、扇区过滤、自适应lookahead、逃逸机制）
        # 🔥 GPT建议：传递owner参数，确保所有API调用都传递owner
        self.minimal_avoidance = MinimalAvoidanceOptimized(api, minimal_config, owner="AvoidancePlanner")
        
        if self.use_hierarchical:
            hierarchical_config = {
                'phase_a_cruise_altitude': avoidance_cfg.get('phase_a_cruise_altitude', 25.0),
                'phase_b_altitude': avoidance_cfg.get('phase_b_altitude', 15.0),
                'phase_c_start_distance': avoidance_cfg.get('phase_c_start_distance', 10.0),
                'phase_c_final_altitude': avoidance_cfg.get('phase_c_final_altitude', 5.0),
                'phase_a_speed': avoidance_cfg.get('phase_a_speed', 7.0),
                'phase_c_speed': avoidance_cfg.get('phase_c_speed', 1.0),
                # 🔥 新C阶段Feature Flag
                'use_new_c_stage': avoidance_cfg.get('use_new_c_stage', True),
                'c_stage_version': avoidance_cfg.get('c_stage_version', 'new_modular'),
            }
            self.hierarchical_navigator = HierarchicalNavigator(api, self.minimal_avoidance, hierarchical_config)
        else:
            self.hierarchical_navigator = None

    def _normalize_pos(self, pos: Optional[Tuple[float, float, float]]) -> Optional[Tuple[float, float, float]]:
        """标准化位置（使用统一工具函数）"""
        return normalize_position(pos)

    def safe_get_pos(self, sensors: Dict) -> Optional[np.ndarray]:
        p = sensors.get('position')
        if p is None:
            try:
                p = self.api.get_position()
            except Exception as e:
                print("safe_get_pos api.get_position 异常:", e)
                return None
        normalized = self._normalize_pos(p)
        if normalized is None:
            return None
        return np.array(normalized, dtype=float)

    def __del__(self):
        try:
            if hasattr(self, 'sensor_cache') and self.sensor_cache_started:
                self.sensor_cache.stop()
        except Exception:
            pass

    def set_goal(self, goal_pos: Tuple[float, float, float]):
        if self.use_apf and self.lock_height:
            normalized_goal = self._normalize_pos(goal_pos)
            if normalized_goal:
                goal_pos = (normalized_goal[0], normalized_goal[1], self.safe_altitude)
            else:
                goal_pos = (goal_pos[0], goal_pos[1], self.safe_altitude)

        if self.current_goal is None or not np.allclose(np.array(self.current_goal), np.array(goal_pos), atol=0.1):
            self.current_goal = goal_pos
            self._initial_height = goal_pos[2]
        else:
            self.current_goal = goal_pos

    def move_to_goal_with_avoidance(self, goal_pos: Tuple[float, float, float],
                                    max_speed: float = 5.0,
                                    arrival_threshold: float = 1.0,
                                    log_callback=None,
                                    timeout: Optional[float] = None,
                                    mode: str = "full",
                                    detector_facade=None,
                                    semantic_target: Optional[str] = None,
                                    custom_texts: Optional[list] = None,
                                    task_description: str = "inspect",
                                    allow_c_stage: bool = True,  # 🔥 Part 2: 是否允许进入C阶段
                                    **kwargs) -> bool:  # 🔥 透传其他参数（如VLM参数）
        """
        主入口：移动到目标点（APF模式）
        
        简化：专注于APF模式，不再支持Hybrid模式
        """
        if timeout is not None:
            start_time = time.time()
            def timeout_check():
                if time.time() - start_time > timeout:
                    print(f"⚠️  到达目标超时（{timeout}秒），停止任务")
                    return True
                return False
        else:
            timeout_check = lambda: False
        
        # 默认使用新的分层导航系统（效果最好）
        if self.use_hierarchical and self.hierarchical_navigator is not None:
            print(f"  🚀 避障模块开始工作（分层导航模式，mode={mode}），目标: ({goal_pos[0]:.2f}, {goal_pos[1]:.2f}, {goal_pos[2]:.2f})")
            # 🔥 P0-1修复：AvoidancePlanner不再获取/释放lease，由HierarchicalNavigator统一管理
            # 🔥 删除fast模式：C阶段是核心，所有流程都应该进入C阶段
            # fast模式已废弃，统一使用auto模式
            skip_phase_c = False  # 不再跳过C阶段
            # 🔥 Part 2: 如果task_description是"search"，默认不允许进入C阶段
            from utils.logger import get_logger
            logger = get_logger()
            if task_description == "search":
                allow_c_stage = False
                logger.info(f"[SEARCH] call navigator fly_to allow_c_stage=False (task_description=search)")
            else:
                # 从参数读取（如果显式传入）
                allow_c_stage = allow_c_stage  # 使用参数值（默认True）
            
            result = self.hierarchical_navigator.fly_to(
                goal_pos, 
                mode=mode, 
                skip_phase_c=skip_phase_c,
                overall_timeout=timeout,  # 🔥 传递超时参数
                detector_facade=detector_facade,
                semantic_target=semantic_target,
                custom_texts=custom_texts,
                task_description=task_description,
                allow_c_stage=allow_c_stage,  # 🔥 Part 2: 传递allow_c_stage
                **kwargs  # 透传其他参数（如VLM参数）
            )
            return result
        elif self.use_minimal and self.minimal_avoidance is not None:
            print(f"  🚀 避障模块开始工作（MinimalAvoidance模式），目标: ({goal_pos[0]:.2f}, {goal_pos[1]:.2f}, {goal_pos[2]:.2f})")
            return self.minimal_avoidance.move_to_goal(goal_pos)
        else:
            # 如果新系统未初始化，尝试初始化
            if self.minimal_avoidance is None:
                print("  ⚠️  新避障系统未初始化，正在初始化...")
                avoidance_cfg = self.config.get('avoidance', {})
                minimal_config = {
                    'lookahead_distance': avoidance_cfg.get('lookahead_distance', 12.0),
                    'max_speed': avoidance_cfg.get('max_speed', 3.5),
                    'apf_repulsive_range': avoidance_cfg.get('apf_repulsive_range', 4.0),
                    'apf_k_attr': avoidance_cfg.get('apf_k_attr', 3.5),
                    'apf_k_rep': avoidance_cfg.get('apf_k_rep', 3.0),
                    'obstacle_avoidance_height_boost': avoidance_cfg.get('obstacle_avoidance_height_boost', 2.0),
                    'safe_height': avoidance_cfg.get('safe_height', 5.0),
                }
                # 使用优化版 MinimalAvoidanceOptimized
                self.minimal_avoidance = MinimalAvoidanceOptimized(self.api, minimal_config)
                
                if self.use_hierarchical:
                    hierarchical_config = {
                        'phase_a_cruise_altitude': avoidance_cfg.get('phase_a_cruise_altitude', 25.0),
                        'phase_b_altitude': avoidance_cfg.get('phase_b_altitude', 15.0),
                        'phase_c_start_distance': avoidance_cfg.get('phase_c_start_distance', 10.0),
                        'phase_c_final_altitude': avoidance_cfg.get('phase_c_final_altitude', 5.0),
                        'phase_a_speed': avoidance_cfg.get('phase_a_speed', 7.0),
                        'phase_c_speed': avoidance_cfg.get('phase_c_speed', 1.0),
                        # 🔥 新C阶段Feature Flag
                        'use_new_c_stage': avoidance_cfg.get('use_new_c_stage', True),
                        'c_stage_version': avoidance_cfg.get('c_stage_version', 'new_modular'),
                    }
                    self.hierarchical_navigator = HierarchicalNavigator(self.api, self.minimal_avoidance, hierarchical_config)
                    print(f"  🚀 避障模块开始工作（分层导航模式），目标: ({goal_pos[0]:.2f}, {goal_pos[1]:.2f}, {goal_pos[2]:.2f})")
                    return self.hierarchical_navigator.fly_to(
                        goal_pos,
                        detector_facade=detector_facade,
                        semantic_target=semantic_target,
                        custom_texts=custom_texts,
                        task_description=task_description
                    )
                else:
                    print(f"  🚀 避障模块开始工作（MinimalAvoidance模式），目标: ({goal_pos[0]:.2f}, {goal_pos[1]:.2f}, {goal_pos[2]:.2f})")
                    return self.minimal_avoidance.move_to_goal(goal_pos)
            else:
                print("  ⚠️  避障系统初始化失败")
                return False

    def move_to_goal_with_hybrid(self, goal_pos: Tuple[float, float, float],
                                 max_speed: float = 5.0,
                                 arrival_threshold: float = 1.0,
                                 log_callback=None,
                                 timeout_check=None) -> bool:
        """
        Hybrid模式（A*全局规划 + DWA局部避障）
        
        工作流程：
        1. 使用A*规划全局路径
        2. 使用DWA进行局部避障
        3. 跟踪全局路径，遇到障碍物时用DWA绕行
        """
        if not HYBRID_AVAILABLE or self.dwa_planner is None or self.local_grid is None:
            print("  ⚠️  Hybrid模式组件未初始化，回退到APF模式")
            return self._move_to_goal_with_apf(goal_pos, max_speed, arrival_threshold, log_callback, timeout_check)
        
        print(f"  📍 使用 Hybrid 模式（A* + DWA）")
        
        # 设置目标
        self.set_goal(goal_pos)
        
        # 获取当前位置
        try:
            current_pos = self.api.get_position()
            distance = np.linalg.norm(np.array(current_pos) - np.array(goal_pos))
            estimated_time = (distance / max_speed) * 2.5 + 60
            max_iterations = int(self.local_loop_freq * estimated_time)
            print(f"  📏 目标距离: {distance:.2f}m, 预计时间: {estimated_time:.1f}秒, 最大迭代: {max_iterations}")
        except:
            max_iterations = int(self.local_loop_freq * 300)
        
        # 启动传感器缓存
        if not self.sensor_cache_started:
            try:
                self.sensor_cache.start()
                self.sensor_cache_started = True
                print("  ✓ 传感器缓存已启动")
            except Exception as e:
                print(f"  ❌ sensor_cache start failed: {e}")
            time.sleep(0.2)
        
        # 初始A*全局路径规划
        global_path = None
        global_path_index = 0
        if self.astar_planner:
            try:
                print("  🔍 开始全局路径规划（A*）...")
                current_pos = self.api.get_position()
                # 等待传感器数据
                time.sleep(0.3)
                sensors = self.sensor_cache.get_latest()
                lidar_points = sensors.get('lidar')
                
                if lidar_points is not None and len(lidar_points) > 0:
                    # 转换点云到世界坐标
                    if self.grid_mapper:
                        world_points = np.array(self.grid_mapper.lidar_to_world(
                            lidar_points, tuple(current_pos), sensors.get('orientation', (1,0,0,0))
                        ), dtype=float)
                    else:
                        world_points = np.array(lidar_points, dtype=float) + np.array(current_pos)
                    
                    # 构建障碍物地图（采样点云）
                    if len(world_points) > 500:
                        indices = np.linspace(0, len(world_points)-1, 500, dtype=int)
                        world_points = world_points[indices]
                    
                    # 转换为网格坐标
                    origin = tuple(current_pos)
                    obstacle_grid = self.grid_mapper.world_to_grid(world_points, origin=origin)
                    
                    self.astar_planner.clear_obstacles()
                    if len(obstacle_grid) > 0:
                        self.astar_planner.add_obstacles(obstacle_grid)
                    
                    # A*规划（初始规划使用更长的超时时间）
                    base_timeout = self.config.get('avoidance', {}).get('astar_timeout', 1.0)
                    # 根据距离动态调整超时时间：每10米增加0.5秒，最小1秒，最大10秒
                    goal_distance = np.linalg.norm(np.array(goal_pos) - current_pos)
                    dynamic_timeout = max(1.0, min(10.0, base_timeout + (goal_distance / 10.0) * 0.5))
                    print(f"  ⏱️  A*规划超时设置: {dynamic_timeout:.1f}秒（距离: {goal_distance:.1f}m）")
                    global_path = self.astar_planner.plan(
                        tuple(current_pos), tuple(goal_pos),
                        origin_world=origin, timeout=dynamic_timeout
                    )
                    
                    if global_path and len(global_path) > 0:
                        print(f"  ✓ 全局路径规划成功: {len(global_path)}个航点")
                        global_path = [np.array(p, dtype=float) for p in global_path]
                    else:
                        print("  ⚠️  全局路径规划失败，将使用DWA直接避障")
                else:
                    print("  ⚠️  无法获取点云数据，将使用DWA直接避障")
            except Exception as e:
                print(f"  ⚠️  全局路径规划异常: {e}，将使用DWA直接避障")
                import traceback
                traceback.print_exc()
        
        # 主循环：DWA局部避障
        iteration = 0
        while iteration < max_iterations:
            iteration += 1
            
            # 检查超时
            if timeout_check and timeout_check():
                print(f"  ⚠️  到达目标超时，停止任务")
                return True
            
            # 获取传感器数据
            sensors = self.sensor_cache.get_latest()
            if not sensors.get('_fresh', False):
                time.sleep(0.1)
                continue
            
            current_pos = sensors.get('position')
            if current_pos is None:
                time.sleep(0.1)
                continue
            
            current_pos = np.array(current_pos, dtype=float)
            
            # 检查是否到达目标
            distance_to_goal = np.linalg.norm(current_pos - np.array(goal_pos))
            if distance_to_goal < arrival_threshold:
                print(f"  ✓ 到达目标（距离: {distance_to_goal:.2f}m）")
                return True
            
            # 获取局部目标（全局路径的下一个航点，或最终目标）
            local_goal = np.array(goal_pos, dtype=float)
            if global_path and global_path_index < len(global_path):
                # 检查是否到达当前航点
                dist_to_wp = np.linalg.norm(current_pos - global_path[global_path_index])
                if dist_to_wp < 2.0:  # 到达航点，切换到下一个
                    global_path_index += 1
                    if global_path_index < len(global_path):
                        local_goal = global_path[global_path_index]
                else:
                    local_goal = global_path[global_path_index]
            
            # 获取LiDAR点云
            lidar_points = sensors.get('lidar')
            if lidar_points is None:
                time.sleep(0.1)
                continue
            
            lidar_points = np.array(lidar_points, dtype=float)
            if len(lidar_points) == 0:
                time.sleep(0.1)
                continue
            
            # 转换点云到世界坐标
            orientation = sensors.get('orientation', (1,0,0,0))
            if self.grid_mapper:
                world_points = np.array(self.grid_mapper.lidar_to_world(
                    lidar_points, tuple(current_pos), orientation
                ), dtype=float)
            else:
                world_points = lidar_points + current_pos
            
            # 构建局部栅格
            try:
                local_grid_res = self.config.get('avoidance', {}).get('local_grid_resolution', 0.3)
                max_range = self.config.get('avoidance', {}).get('lookahead_distance', 10.0)
                
                # 调试：检查点云数据
                if iteration % 50 == 0:
                    print(f"  🔍 [栅格调试] 输入点云: {len(world_points)}个点, 当前位置: {current_pos}, 最大范围: {max_range}m")
                    if len(world_points) > 0:
                        # 计算点云到无人机的距离
                        rel_points = world_points - current_pos
                        dists = np.linalg.norm(rel_points[:, :2], axis=1)  # 水平距离
                        in_range = np.sum(dists <= max_range)
                        print(f"  🔍 [栅格调试] 范围内点数: {in_range}/{len(world_points)}, 最近点距离: {np.min(dists):.2f}m, 最远点距离: {np.max(dists):.2f}m")
                
                # 临时禁用地面过滤，验证是否为问题原因
                local_grid_data, grid_origin, grid_shape = self.local_grid.pointcloud_to_local_grid(
                    world_points, current_pos,
                    filter_ground=False,  # 临时禁用地面过滤
                    ground_threshold=self.config.get('avoidance', {}).get('ground_threshold', -0.3),
                    min_range=0.4,
                    max_range=max_range
                )
                
                # 栅格膨胀
                inflation_radius = self.config.get('avoidance', {}).get('inflation_radius', 0.8)
                inflated_grid = self.local_grid.inflate_grid(
                    local_grid_data, inflation_radius
                )
                
                # 调试：统计障碍物数量
                obstacle_count = np.sum(inflated_grid)
                total_cells = inflated_grid.size
                obstacle_ratio = obstacle_count / total_cells if total_cells > 0 else 0.0
                
                # DWA规划
                goal_direction = local_goal - current_pos
                goal_distance = np.linalg.norm(goal_direction)
                if goal_distance > 1e-6:
                    goal_direction = goal_direction / goal_distance
                else:
                    goal_direction = np.array([1.0, 0.0, 0.0])  # 默认方向
                
                # 获取当前速度（用于动态窗口）
                current_velocity = None
                try:
                    vel = self.api.get_velocity()
                    if vel and len(vel) >= 3:
                        current_velocity = np.array(vel[:3], dtype=float)
                except:
                    pass
                
                # 获取距离变换地图（如果可用）
                distance_map = getattr(self.local_grid, '_last_distance_map', None)
                
                velocity = self.dwa_planner.plan(
                    goal_direction, inflated_grid, grid_origin, local_grid_res, tuple(current_pos), current_velocity, distance_map
                )
                
                # 调试输出（每50次迭代）
                if iteration % 50 == 0:
                    if velocity is not None:
                        vel_norm = np.linalg.norm(velocity)
                        print(f"  🔍 [DWA调试] 速度: {vel_norm:.2f}m/s {velocity[:2]}, 障碍物: {obstacle_count}/{total_cells} ({obstacle_ratio*100:.1f}%), 栅格: {inflated_grid.shape}, 分辨率: {local_grid_res:.2f}m")
                    else:
                        print(f"  ⚠️ [DWA调试] 规划失败，未找到安全速度, 障碍物: {obstacle_count}/{total_cells} ({obstacle_ratio*100:.1f}%)")
                
                if velocity is not None:
                    # 应用速度
                    self._apply_velocity(velocity, duration=0.1)
                else:
                    # DWA规划失败，停止并尝试后退
                    print(f"  ⚠️  DWA未找到安全速度，停止并尝试后退")
                    # 尝试后退
                    back_velocity = -goal_direction * 0.5  # 后退速度0.5m/s
                    back_velocity = np.append(back_velocity, 0.0)  # Z轴为0
                    self._apply_velocity(back_velocity, duration=0.2)
                
            except Exception as e:
                print(f"  ⚠️  DWA规划异常: {e}")
                self._apply_velocity(np.array([0.0, 0.0, 0.0]), duration=0.1)
            
            # 日志输出
            if iteration % 50 == 0:
                current_height = get_height_from_position(current_pos)
                print(f"  📍 Hybrid: 位置({current_pos[0]:.2f}, {current_pos[1]:.2f}, {current_pos[2]:.2f}) 高度:{current_height:.1f}m, 距离:{distance_to_goal:.1f}m")
            
            time.sleep(1.0 / self.local_loop_freq)
        
        print("Hybrid exceeded max iterations")
        return False

    # 已删除：_move_to_goal_with_hybrid_legacy() 方法（约655行）
    # 原因：专注于APF模式，Hybrid模式代码不再需要
    # 如果将来需要Hybrid模式，可以从git历史中恢复

    def _move_to_goal_with_apf(self, goal_pos: Tuple[float, float, float], max_speed: float, arrival_threshold: float, log_callback=None, timeout_check=None) -> bool:
        print(f"  📍 使用 APF 模式")
        # 检查目标高度（AirSim NED坐标系，Z向下为正）
        # Z > 0: 在地面以下，实际高度 = Z
        # Z < 0: 在地面以上，实际高度 = -Z
        if goal_pos[2] >= 0:
            goal_height = goal_pos[2]  # 在地面或地面以下
        else:
            goal_height = -goal_pos[2]  # 在地面以上
        
        # 🔥 关键改进：如果目标高度低于20m，先飞到目标上空的20m高度，到达后再下降
        cruise_altitude = 20.0  # 巡航高度20米
        if goal_height < (cruise_altitude - 1.0):
            print(f"  📍 目标高度({goal_height:.1f}m)低于巡航高度({cruise_altitude:.1f}m)，将先飞到目标上空的20m高度再下降")
            # 第一阶段：飞到目标上方的巡航高度（20m）
            intermediate_goal = (goal_pos[0], goal_pos[1], -cruise_altitude)
            self._intermediate_goal = goal_pos  # 保存最终目标
            self._need_descent = True
            goal_pos = intermediate_goal
        else:
            self._intermediate_goal = None
            self._need_descent = False
        
        if goal_pos[2] > 0:
            print(f"  ⚠️  警告：目标高度 {goal_pos[2]:.2f}m 在地面以上（不合理），将使用安全高度 {-self.safe_altitude:.2f}m")
            goal_pos = (goal_pos[0], goal_pos[1], -self.safe_altitude)
        
        self.set_goal(goal_pos)
        
        # 获取当前位置以计算距离
        try:
            current_pos = self.api.get_position()
            distance = np.linalg.norm(np.array(current_pos) - np.array(goal_pos))
            # 根据距离动态计算最大时间：距离/速度 * 安全系数（2.5倍）+ 基础时间（60秒）
            estimated_time = (distance / max_speed) * 2.5 + 60
            max_iterations = int(self.local_loop_freq * estimated_time)
            print(f"  📏 目标距离: {distance:.2f}m, 预计时间: {estimated_time:.1f}秒, 最大迭代: {max_iterations}")
        except:
            # 如果无法获取位置，使用默认值
            max_iterations = int(self.local_loop_freq * 300)  # 默认5分钟
            print(f"  ⚠️  无法获取当前位置，使用默认最大迭代: {max_iterations}")
        iteration = 0
        takeoff_time = time.time()
        
        # 初始化模块（延迟初始化，因为需要normalize_pos方法）
        if self.sensor_processor is None:
            from modules.avoidance.sensor_processor import SensorProcessor
            avoidance_cfg = self.config.get('avoidance', {})
            self.sensor_processor = SensorProcessor(
                self.sensor_cache, 
                self.grid_mapper, 
                self._normalize_pos,
                config=avoidance_cfg
            )
        
        if self.replan_handler is None:
            from modules.avoidance.replan_handler import ReplanHandler
            self.replan_handler = ReplanHandler(
                self.config.get('avoidance', {}), 
                self.replan_trigger, 
                self.path_tracker, 
                self.fallback_handler,
                self.climb_manager,
                self.trajectory_logger
            )
        
        # 重置所有模块状态
        self.deadlock_handler.reset()
        self.climb_manager.reset()
        self.trajectory_logger.initialize(np.array([0, 0, 0]), goal_pos)  # 临时初始化，会在循环中更新
        self.last_avoidance_time = 0
        
        # 重置APF规划器的速度平滑状态
        if self.apf_planner is not None:
            self.apf_planner.reset_smooth_state()

        if not self.sensor_cache_started:
            try:
                self.sensor_cache.start()
                self.sensor_cache_started = True
                print("  ✓ 传感器缓存已启动")
            except Exception as e:
                print(f"  ❌ sensor_cache start failed (apf): {e}")
            time.sleep(0.2)

        # ========== 初始路径规划（跳过，直接使用APF） ==========
        # 🔥 关键改进：跳过初始A*规划，直接使用APF模式
        # A*规划太慢且容易超时，APF更快速稳定
        print(f"  🔍 跳过初始路径规划，直接使用APF模式（快速稳定）")
        initial_path = None
        # 注释掉A*规划代码，直接使用APF
        """
        try:
            # 获取当前位置和点云数据
            current_pos = self.api.get_position()
            current_pos_array = np.array(current_pos, dtype=float)
            
            # 等待传感器数据稳定
            time.sleep(0.3)
            
            # 获取点云数据
            if self.sensor_processor is None:
                from modules.avoidance.sensor_processor import SensorProcessor
                avoidance_cfg = self.config.get('avoidance', {})
                self.sensor_processor = SensorProcessor(
                    self.sensor_cache, 
                    self.grid_mapper, 
                    self._normalize_pos,
                    config=avoidance_cfg
                )
            
            # 获取处理后的传感器数据
            sensor_data = self.sensor_processor.get_processed_data(self.api, self._velocity_lock)
            if sensor_data is None:
                # 如果无法获取数据，等待并重试
                time.sleep(0.5)
                sensor_data = self.sensor_processor.get_processed_data(self.api, self._velocity_lock)
            
            if sensor_data and 'world_points' in sensor_data:
                world_points = sensor_data['world_points']
                
                # 使用replan_trigger进行初始路径规划
                if self.replan_trigger and self.replan_trigger.use_astar and self.replan_trigger.astar_planner:
                    goal_distance = np.linalg.norm(np.array(goal_pos) - current_pos_array)
                    print(f"  📍 规划路径: ({current_pos[0]:.1f}, {current_pos[1]:.1f}, {current_pos[2]:.1f}) -> ({goal_pos[0]:.1f}, {goal_pos[1]:.1f}, {goal_pos[2]:.1f}), 距离: {goal_distance:.1f}m")
                    
                    # 对于初始规划，使用更大的搜索范围（至少覆盖到目标点）
                    # 临时扩大搜索范围用于初始规划
                    original_radius = self.replan_trigger.replan_search_radius
                    # 搜索范围至少是到目标距离的1.5倍，但不超过50米
                    initial_search_radius = min(max(goal_distance * 1.5, original_radius), 50.0)
                    self.replan_trigger.replan_search_radius = initial_search_radius
                    
                    try:
                        initial_path = self.replan_trigger.trigger(world_points, current_pos_array, np.array(goal_pos, dtype=float))
                    finally:
                        # 恢复原始搜索范围
                        self.replan_trigger.replan_search_radius = original_radius
                    
                    if initial_path and len(initial_path) > 0:
                        print(f"  ✓ 初始路径规划成功: {len(initial_path)}个航点")
                        # 设置路径跟踪器
                        self.path_tracker.set_path(initial_path, current_pos_array)
                        print(f"  📍 将跟踪规划路径，而不是直接APF飞行")
                    else:
                        print(f"  ⚠️  初始路径规划失败，将使用直接APF模式（直线飞行）")
                else:
                    print(f"  ⚠️  A*规划器不可用，将使用直接APF模式")
            else:
                print(f"  ⚠️  无法获取点云数据，将使用直接APF模式")
        except Exception as e:
            print(f"  ⚠️  初始路径规划异常: {e}，将使用直接APF模式")
            import traceback
            traceback.print_exc()
        """

        # 🔥 关键改进：先上升到20m高度（避免低空障碍物）
        # 使用20m作为巡航高度，可以避免大部分低空障碍物
        cruise_altitude = 20.0  # 巡航高度20米
        try:
            current_pos_init = self.api.get_position()
            # 使用统一的高度计算工具函数
            current_height_init = get_height_from_position(current_pos_init)
            if current_height_init < (cruise_altitude - 1.0):
                print(f"  ⬆️  初始高度过低({current_height_init:.1f}m < {cruise_altitude:.1f}m)，先上升到巡航高度20m...")
                climb_speed = 1.5  # 🔥 直接使用1.5m/s，快速上升到20m
                height_to_climb = cruise_altitude - current_height_init
                climb_time = height_to_climb / climb_speed
                
                with self._velocity_lock:
                    self.api.move_by_velocity(0.0, 0.0, -climb_speed, duration=climb_time + 1.0)
                
                # 🔥 快速上升到巡航高度（减少等待时间）
                start_time = time.time()
                timeout = climb_time + 3.0  # 减少超时时间
                while time.time() - start_time < timeout:
                    try:
                        pos = self.api.get_position()
                        # 使用统一的高度计算工具函数
                        height = get_height_from_position(pos)
                        if height >= (cruise_altitude - 1.0):  # 放宽容差到1m，避免等待太久
                            print(f"  ✓ 已到达巡航高度: {height:.2f}m (Z={pos[2]:.2f})")
                            break
                        with self._velocity_lock:
                            self.api.move_by_velocity(0.0, 0.0, -climb_speed, duration=0.3)  # 更频繁发送命令
                    except:
                        pass
                    time.sleep(0.1)  # 减少等待时间
                else:
                    print(f"  ⚠️  上升超时，继续执行（当前高度可能已接近目标）...")
                
                # 稳定一下
                with self._velocity_lock:
                    self.api.move_by_velocity(0.0, 0.0, 0.0, duration=0.5)
                time.sleep(0.5)
        except Exception as e:
            print(f"  ⚠️  初始高度检查异常: {e}，继续执行...")
        
        print(f"  🚀 开始 APF 避障循环（最大迭代: {max_iterations}）")
        
        while iteration < max_iterations:
            if timeout_check and timeout_check():
                print("_move_to_goal_with_apf: timeout")
                return False
            iteration += 1
            
            if iteration % 100 == 0:
                print(f"  📊 APF 迭代 {iteration}/{max_iterations}")
            
            # 1. 获取传感器数据
            sensor_data = self.sensor_processor.get_processed_data(self.api, self._velocity_lock)
            if sensor_data is None:
                    continue
            
            current_pos = sensor_data['current_pos']
            world_points = sensor_data['world_points']
            sensors = sensor_data['sensors']
            
            # 计算距离目标
            distance_to_goal = np.linalg.norm(current_pos - np.array(self.current_goal))
            
            # 初始化起点（仅第一次）
            if self.trajectory_logger.start_position is None:
                self.trajectory_logger.initialize(current_pos, goal_pos)
            
            # 2. 记录轨迹（每10次迭代记录一次）
            if iteration % 10 == 0:
                try:
                    velocity = self.api.get_velocity()
                except:
                    velocity = (0.0, 0.0, 0.0)
                self.trajectory_logger.log_position_update(
                    current_pos, velocity, distance_to_goal, iteration, 
                    self.path_tracker.following if hasattr(self, 'path_tracker') else False
                )

            # 3. 死锁检测和恢复（限制频率，避免无限循环）
            time_since_takeoff = time.time() - takeoff_time
            # 获取当前速度用于死锁检测（如果速度正常，不认为是卡住）
            try:
                velocity = self.api.get_velocity()
                velocity_array = np.array(velocity, dtype=float)
            except:
                velocity_array = None
            goal_arr = (
                np.array(self.current_goal, dtype=float)
                if getattr(self, "current_goal", None) is not None
                else None
            )
            if self.deadlock_handler.check_stuck(
                current_pos,
                time_since_takeoff,
                velocity_array,
                goal_pos=goal_arr,
            ):
                # 限制恢复频率：每10次迭代最多恢复1次
                if not hasattr(self, '_last_recovery_iteration'):
                    self._last_recovery_iteration = 0
                if iteration - self._last_recovery_iteration < 10:
                    # 跳过本次恢复，继续执行
                    pass
                else:
                    self._last_recovery_iteration = iteration
                    self.trajectory_logger.log_deadlock_recovery()
                    success, new_pos = self.deadlock_handler.recover(
                        current_pos,
                        np.array(self.current_goal, dtype=float),
                        max_speed,
                        self.api,
                        self._velocity_lock,
                        self.sensor_cache,
                        self._normalize_pos,
                        minimal_avoidance=getattr(self, "minimal_avoidance", None),
                    )
                    if success and new_pos is not None:
                        current_pos = new_pos
                        distance_to_goal = np.linalg.norm(current_pos - np.array(self.current_goal))
                    # 无论成功与否都继续，避免卡死
                continue

            # 4. 到达检查
            if distance_to_goal < arrival_threshold:
                # 如果到达了中间目标（目标上空），需要下降到最终目标
                if hasattr(self, '_need_descent') and self._need_descent and hasattr(self, '_intermediate_goal') and self._intermediate_goal is not None:
                    print(f"  ✓ 已到达目标上空，开始下降到最终目标...")
                    # 切换到最终目标
                    self.set_goal(self._intermediate_goal)
                    self._need_descent = False
                    # 短暂悬停稳定
                    with self._velocity_lock:
                        self.api.move_by_velocity(0.0, 0.0, 0.0, duration=0.5)
                    time.sleep(0.5)
                    continue
                else:
                    print("APF reached goal.")
                    self.trajectory_logger.log_arrival(current_pos, distance_to_goal, iteration)
                    return True

            # 5. 碰撞检测（返回详细信息）
            obstacle_info = {
                'forward_blocked': False,
                'min_distance': float('inf'),
                'front_sector_count': 0,
                'front_sector_density': 0.0,
                'obstacle_points': np.zeros((0,3), dtype=float)
            }
            forward_blocked = False
            current_time = time.time()
            if current_time - self.last_avoidance_time >= self.avoidance_cooldown:
                if self.enable_immediate_collision_check and len(world_points) > 0:
                    obstacle_info = self.collision_detector.check_forward_blocked(
                        world_points, current_pos, np.array(self.current_goal, dtype=float)
                    )
                    forward_blocked = obstacle_info.get('forward_blocked', False)
                    
                    if forward_blocked:
                        # 立即记录并短暂停
                        self.last_avoidance_time = current_time
                        self.trajectory_logger.log_obstacle_detected(
                            current_pos, distance_to_goal, iteration, 
                            getattr(self.replan_handler, 'continuous_avoidance_count', 0)
                        )
                        
                        # ask replan_trigger whether to replan (allows cooldown & reason)
                        current_speed = 0.0
                        try:
                            if hasattr(self.api, 'get_velocity'):
                                vel = self.api.get_velocity()
                                if vel and len(vel) >= 2:
                                    current_speed = np.linalg.norm(np.array(vel[:2]))
                        except Exception:
                            pass
                        
                        should, reason = self.replan_trigger.should_replan(
                            obstacle_info,
                            current_pos, 
                            self.current_goal, 
                            getattr(self, 'path_tracker', None), 
                            current_speed
                        )
                        
                        if should:
                            # stop / decelerate smoothly
                            with self._velocity_lock:
                                try:
                                    # smooth stop: send small reverse/zero for 0.2s to avoid jitter
                                    self.api.move_by_velocity(0.0, 0.0, 0.0, duration=0.2)
                                except Exception:
                                    pass
                            
                            # orchestrate replan
                            result = self.replan_handler.handle_obstacle_blocked(
                                current_pos, self.current_goal, world_points,
                                self.sensor_processor, self.api, self._velocity_lock,
                                max_speed, arrival_threshold, iteration
                            )
                            # result handling: 'climbing'|'tracking'|'fallback'
                            if result == 'tracking':
                                # path_tracker will be following; go to next loop
                                continue
                            elif result == 'climbing':
                                # climb_manager is acting; skip to next loop
                                continue
                            elif result == 'fallback':
                                # fallback executed; continue to let APF or path_tracker act after fallback
                                continue
            else:
                self.replan_handler.reset_continuous_count()

            # 7. 路径跟踪模式
            if self.path_tracker.following:
                try:
                    # 🔥 路径跟踪也使用自适应速度
                    distance_threshold = 15.0  # 距离阈值（米）
                    fast_speed = 4.5  # 远距离速度（m/s）
                    slow_speed = 1.5  # 近距离速度（m/s）
                    
                    if distance_to_goal > distance_threshold:
                        adaptive_speed = fast_speed
                    else:
                        speed_ratio = distance_to_goal / distance_threshold
                        adaptive_speed = slow_speed + (fast_speed - slow_speed) * speed_ratio
                    
                    adaptive_speed = max(slow_speed, min(adaptive_speed, fast_speed))
                    
                    path_completed, _ = self.path_tracker.step(
                        current_pos, world_points, adaptive_speed, arrival_threshold
                    )
                    if path_completed:
                        print("  ✓ 路径跟踪完成，切换回APF模式")
                        self.trajectory_logger.log_path_tracking_completed(current_pos, distance_to_goal, iteration)
                        self.path_tracker.reset()
                except Exception as e:
                    print(f"  ❌ 路径跟踪异常: {e}")
                    self.path_tracker.reset()
                
                if iteration % 20 == 0 and self.path_tracker.global_path:
                    idx = min(self.path_tracker.global_path_index, len(self.path_tracker.global_path) - 1)
                    next_wp = self.path_tracker.global_path[idx]
                    dist_to_wp = np.linalg.norm(current_pos - next_wp)
                    print(f"  📍 路径跟踪: 位置({current_pos[0]:.2f}, {current_pos[1]:.2f}, {current_pos[2]:.2f}), 航点 {idx+1}/{len(self.path_tracker.global_path)}, 距离航点: {dist_to_wp:.2f}m, 距离目标: {distance_to_goal:.2f}m")
                
                time.sleep(1.0 / self.local_loop_freq)
                continue
            
            # 8. 上升管理（优先级：如果正在上升，跳过APF控制）
            climb_status = self.climb_manager.check_climb_status(current_pos, self.api, self._velocity_lock)
            if climb_status == 'climbing':
                # 正在上升，等待上升完成
                time.sleep(0.1)
                continue
            elif climb_status == 'continue':
                # 需要继续上升
                time.sleep(0.1)
                continue
            elif climb_status == 'completed':
                # 上升完成，短暂稳定后继续
                time.sleep(0.3)
                continue
            
            # 8.5 🔥 简化高度控制：保持在20m巡航高度，不要频繁调整
            # 使用统一的高度计算工具函数
            current_height = get_height_from_position(current_pos)
            
            # 检查是否撞地（高度 < 0.5m）
            if current_height < 0.5:
                    print(f"  🚨 紧急！无人机已撞地（高度{current_height:.2f}m），立即上升！")
                    # 紧急上升
                    with self._velocity_lock:
                        self.api.move_by_velocity(0.0, 0.0, -1.5, duration=0.5)  # 快速上升
                    time.sleep(0.1)
                    continue
            
            # 🔥 关键改进：保持在20m巡航高度，不要频繁调整
            # 只有在高度明显偏离时才调整（±3m容差，更宽松）
            cruise_altitude = 20.0
            height_error = cruise_altitude - current_height
            
            # 🔥 限制最大高度，避免飞得太高（超过25m就下降）
            # 但不要频繁打印，只在真正需要下降时执行
            if current_height > 25.0:
                # 高度过高，通过APF的Z轴速度自然下降（在APF中已经处理）
                # 不在这里强制，避免与APF冲突
                pass
            # 只在高度偏差较大时才调整（避免频繁上下调整导致不稳定）
            elif abs(height_error) > 3.0:
                # 高度偏差较大，需要调整
                if height_error > 0:
                    # 需要上升（高度偏低）
                    if self.climb_manager.can_try_climb():
                        # 🔥 修复：使用cruise_altitude而不是safe_altitude
                        # 临时修改climb_manager的safe_altitude为cruise_altitude
                        original_safe = self.climb_manager.safe_altitude
                        self.climb_manager.safe_altitude = cruise_altitude
                        if self.climb_manager.start_climb(current_height, self.api, self._velocity_lock):
                            self.climb_manager.safe_altitude = original_safe  # 恢复
                            time.sleep(0.1)
                            continue
                        self.climb_manager.safe_altitude = original_safe  # 恢复
                # 如果高度过高（>25m），让APF自然下降（不强制）
            
            # 9. APF控制循环（B->A->S：APF势场 → 安全修正 → 平滑 → 执行）
            if self.apf_planner is None:
                print("  ❌ APF规划器未初始化")
                time.sleep(0.1)
                continue
            
            try:
                # 🔥 关键改进：自适应速度控制
                # 根据距离目标动态调整速度：远距离快速赶路，近距离慢速精确
                adaptive_speed = max_speed  # 默认使用传入的max_speed
                distance_threshold = 15.0  # 距离阈值（米）
                fast_speed = 4.5  # 远距离速度（m/s）
                slow_speed = 1.5  # 近距离速度（m/s）
                
                if distance_to_goal > distance_threshold:
                    # 远距离：快速赶路
                    adaptive_speed = fast_speed
                else:
                    # 近距离：慢速精确
                    # 使用线性插值，让速度平滑过渡
                    speed_ratio = distance_to_goal / distance_threshold
                    adaptive_speed = slow_speed + (fast_speed - slow_speed) * speed_ratio
                
                # 限制在合理范围内
                adaptive_speed = max(slow_speed, min(adaptive_speed, fast_speed))
                
                # B层：计算APF势场力（使用自适应速度）
                v_desired = self.apf_planner.compute_apf(world_points, current_pos, np.array(self.current_goal, dtype=float), adaptive_speed)
                # A层：安全修正
                # ⚠️ 测试①：临时关闭safety_filter，测试APF单独行为
                # v_safe = self.safety_filter.apply(v_desired, world_points, current_pos, forward_blocked, max_speed)
                v_safe = v_desired.copy()  # 直接使用APF输出，跳过安全过滤器
                # S层：速度平滑
                v_cmd = self._compute_smooth_velocity(v_safe)
                
                # ⚠️ 调试日志：打印三层速度，便于定位问题
                # 情况A：APF正常但SAFE明显压得很小 → 安全过滤器问题
                # 情况B：APF本身方向抖动 → APF random + path_tracker冲突
                # 情况C：CMD被smooth过度限制 → smooth实际在"抵消你的APF"
                if iteration % 50 == 0:  # 每50次打印一次，避免日志过多
                    v_desired_norm = np.linalg.norm(v_desired)
                    v_safe_norm = np.linalg.norm(v_safe)
                    v_cmd_norm = np.linalg.norm(v_cmd)
                    horiz_desired = np.linalg.norm(v_desired[:2])
                    horiz_safe = np.linalg.norm(v_safe[:2])
                    horiz_cmd = np.linalg.norm(v_cmd[:2])
                    # 显示forward_blocked状态和高度状态
                    height_status_str = "正常"
                    current_height = get_height_from_position(current_pos)
                    if current_height < 0.5:
                        height_status_str = "🚨撞地"
                    elif current_height < (self.safe_altitude - 1.0):
                        height_status_str = "过低"
                    elif current_height > 25.0:
                        height_status_str = "过高"
                    print(f"  🔍 [调试] APF: {v_desired_norm:.2f}m/s (水平:{horiz_desired:.2f}) {v_desired[:2]}")
                    print(f"         SAFE: {v_safe_norm:.2f}m/s (水平:{horiz_safe:.2f}) {v_safe[:2]}, forward_blocked={forward_blocked}, 高度={height_status_str}")
                    print(f"         CMD:  {v_cmd_norm:.2f}m/s (水平:{horiz_cmd:.2f}) {v_cmd[:2]}")
                
                # 日志输出（减少频率，避免卡顿）
                if iteration % 50 == 0:  # 从每20次改为每50次
                    vel_norm = np.linalg.norm(v_cmd)
                    horiz_vel = np.linalg.norm(v_cmd[:2])
                    # 使用统一的高度计算工具函数
                    current_height = get_height_from_position(current_pos)
                    height_status = ""
                    if current_height < 0.5:
                        height_status = f" 🚨 已撞地！({current_height:.2f}m)"
                    elif current_height < (self.safe_altitude - 1.0):
                        height_status = f" ⚠️ 高度过低({current_height:.1f}m < {self.safe_altitude:.1f}m)"
                    elif current_height > 25.0:
                        height_status = f" ⚠️ 高度过高({current_height:.1f}m > 25.0m)"
                    # 显示自适应速度信息
                    speed_mode = "快速" if distance_to_goal > 15.0 else "慢速"
                    print(f"  📍 APF: 位置({current_pos[0]:.2f}, {current_pos[1]:.2f}, {current_pos[2]:.2f}) 高度:{current_height:.1f}m, 速度:{vel_norm:.2f}m/s (模式:{speed_mode}, 目标速度:{adaptive_speed:.2f}m/s), 距离:{distance_to_goal:.1f}m{height_status}")
                
                # 执行
                self._apply_velocity(v_cmd, duration=0.1)
            except Exception as e:
                print(f"  ❌ APF控制异常: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(0.1)
                continue

            time.sleep(1.0 / self.local_loop_freq)

        print("APF exceeded max iterations")
        self.trajectory_logger.avoidance_stats['end_time'] = time.time()
        return False
    
    def get_trajectory_data(self) -> Dict:
        """获取轨迹数据"""
        return self.trajectory_logger.get_data(self.current_goal)

    def _get_next_waypoint(self, pos: np.ndarray) -> np.ndarray:
        if self.global_path is None or self.global_path_index >= len(self.global_path):
            return np.array(self.current_goal, dtype=float)
        wp = np.array(self.global_path[self.global_path_index], dtype=float)
        if np.linalg.norm(pos - wp) < 1.0:
            old = self.global_path_index
            self.global_path_index += 1
            if self.global_path_index < len(self.global_path):
                wp = np.array(self.global_path[self.global_path_index], dtype=float)
                print(f"Reached waypoint {old+1}, switching to {self.global_path_index+1}")
            else:
                print("All waypoints passed, heading to final goal")
        return wp

    # _check_immediate_collision 已移至 modules/avoidance/collision_detector.py
    
    def check_path_clear(self, start_pos: Tuple[float, float, float], 
                        goal_pos: Tuple[float, float, float], 
                        check_distance: float = 5.0) -> bool:
        """
        检查从起点到终点的路径是否畅通
        
        作用：起飞前路径检查，避免起飞后立即撞到障碍物
        
        Args:
            start_pos: 起点位置 (x, y, z)
            goal_pos: 终点位置 (x, y, z)
            check_distance: 检查距离（米），默认5.0米
        
        Returns:
            True表示路径畅通，False表示路径上有障碍物
        """
        try:
            # 获取当前传感器数据
            if not self.sensor_cache_started:
                # 如果传感器缓存未启动，尝试启动
                try:
                    self.sensor_cache.start()
                    self.sensor_cache_started = True
                    time.sleep(0.2)  # 等待传感器数据
                except Exception as e:
                    print(f"  ⚠️  无法启动传感器缓存: {e}")
                    # 如果无法获取传感器数据，默认返回True（允许起飞）
                    return True
            
            sensors = self.sensor_cache.get_latest()
            lidar_points = sensors.get('lidar')
            
            if lidar_points is None:
                # 如果没有LiDAR数据，默认返回True（允许起飞）
                print("  ⚠️  无法获取LiDAR数据，跳过路径检查")
                return True
            
            # 转换为numpy数组后再检查长度
            lidar_points = np.array(lidar_points, dtype=float)
            if len(lidar_points) == 0:
                print("  ⚠️  LiDAR数据为空，跳过路径检查")
                return True
            
            lidar_points = np.array(lidar_points, dtype=float)
            if lidar_points.ndim == 1 and lidar_points.size == 3:
                lidar_points = lidar_points.reshape(1, 3)
            
            # 将LiDAR点云转换为世界坐标
            current_pos = np.array(start_pos, dtype=float)
            if self.grid_mapper and len(lidar_points) > 0:
                try:
                    world_points = np.array(self.grid_mapper.lidar_to_world(
                        lidar_points, tuple(current_pos), sensors.get('orientation', (1,0,0,0))
                    ), dtype=float)
                except Exception:
                    world_points = lidar_points + current_pos
            else:
                world_points = lidar_points + current_pos if len(lidar_points) > 0 else np.zeros((0,3))
            
            # 计算路径方向
            goal_pos_array = np.array(goal_pos, dtype=float)
            path_dir = goal_pos_array - current_pos
            path_dist = np.linalg.norm(path_dir)
            
            if path_dist < 0.1:
                # 起点和终点太近，认为路径畅通
                return True
            
            path_dir_normalized = path_dir / path_dist
            
            # 检查路径上的障碍物
            # 方法：在路径方向上采样点，检查每个采样点附近是否有障碍物
            num_samples = max(5, int(path_dist / 0.5))  # 每0.5米采样一次
            sample_interval = path_dist / num_samples
            safety_margin = 1.0  # 安全边距（米）
            
            obstacles_found = 0
            for i in range(num_samples + 1):
                # 计算采样点位置
                t = i * sample_interval / path_dist
                if t > 1.0:
                    t = 1.0
                sample_pos = current_pos + path_dir_normalized * (t * path_dist)
                
                # 检查采样点附近是否有障碍物
                for obstacle_point in world_points:
                    obstacle_point = np.array(obstacle_point, dtype=float)
                    diff = sample_pos - obstacle_point
                    dist = np.linalg.norm(diff)
                    
                    # 检查是否在安全边距内
                    if dist < safety_margin:
                        # 检查障碍物是否在路径方向上（避免误检侧方障碍物）
                        to_obstacle = obstacle_point - sample_pos
                        if np.linalg.norm(to_obstacle) > 0.1:
                            to_obstacle_normalized = to_obstacle / np.linalg.norm(to_obstacle)
                            # 如果障碍物方向与路径方向夹角小于60度，认为是路径上的障碍物
                            dot_product = np.dot(path_dir_normalized, to_obstacle_normalized)
                            if dot_product > -0.5:  # cos(120度) = -0.5，即夹角小于120度
                                obstacles_found += 1
                                break
                
                # 如果找到多个障碍物，认为路径不畅通
                if obstacles_found >= 2:
                    return False
        
            # 如果找到少量障碍物（可能是误检），认为路径基本畅通
            return obstacles_found < 2
            
        except Exception as e:
            print(f"  ⚠️  路径检查异常: {e}")
            # 异常时默认返回True（允许起飞，由实际飞行时的避障系统处理）
            return True
    
    # 已删除：_get_best_avoidance_direction()
    # 原因：新的3D APF实现直接计算斥力，不再需要扇区分析选择避障方向
    # APF的斥力计算已经能够自动选择最佳避障方向
    
    # 已删除：_compute_apf(), _apply_safety_filters(), _compute_smooth_velocity()
    # 原因：APF算法已移至 modules/planning/apf_planner.py
    # 现在通过 self.apf_planner 调用规划模块的方法
    
    # _apply_safety_filters 已移至 modules/avoidance/safety_filter.py
    
    def _compute_smooth_velocity(self, v_desired: np.ndarray) -> np.ndarray:
        """
        速度平滑：一阶低通滤波
        
        - 使用self._filter_alpha（来自config）作为滤波权重
        - 使用self._prev_velocity_apf记录上一帧输出（与现有字段一致）
        - 如果期望速度明显大于当前速度，快速响应（避免速度过小）
        """
        v_desired = np.array(v_desired, dtype=float)
        
        # 避免非数
        if not np.isfinite(v_desired).all():
            v_desired = np.zeros(3, dtype=float)
        
        # 初始化历史速度
        if not hasattr(self, '_prev_velocity_apf'):
            self._prev_velocity_apf = np.zeros(3, dtype=float)
        
        alpha = float(self._filter_alpha) if hasattr(self, "_filter_alpha") else 0.7  # 🔥 默认0.7，更平滑
        
        # 计算期望速度和当前速度的大小
        desired_speed = np.linalg.norm(v_desired)
        current_speed = np.linalg.norm(self._prev_velocity_apf)
        
        # 如果期望速度明显大于当前速度（加速），使用更大的alpha快速响应
        if desired_speed > current_speed * 1.5 and desired_speed > 0.5:
            # 加速时快速响应
            effective_alpha = min(0.8, alpha * 1.5)
        elif desired_speed < current_speed * 0.5 and desired_speed < 0.3:
            # 如果期望速度过小，可能是计算错误，保持当前速度
            effective_alpha = 0.1
        else:
            effective_alpha = alpha
        
        v_smoothed = effective_alpha * v_desired + (1.0 - effective_alpha) * self._prev_velocity_apf
        
        # 确保最小速度（如果期望速度足够大，平滑后的速度不应该太小）
        smoothed_speed = np.linalg.norm(v_smoothed)
        if desired_speed > 1.0 and smoothed_speed < desired_speed * 0.3:
            # 如果期望速度足够大但平滑后太小，直接使用期望速度
            v_smoothed = v_desired.copy()
        
        # 更新历史
        self._prev_velocity_apf = v_smoothed.copy()
        return v_smoothed
    
    def _apply_velocity(self, v_cmd: np.ndarray, duration: float = 0.1):
        """
        统一封装move_by_velocity，保证加锁与异常处理一致
        """
        vx, vy, vz = float(v_cmd[0]), float(v_cmd[1]), float(v_cmd[2])
        with self._velocity_lock:
            try:
                self.api.move_by_velocity(vx, vy, vz, duration=duration)
            except Exception as e:
                # 常见的短暂异常忽略；其他异常只在较大间隔打印，避免日志淹没
                err = str(e)
                if "IOLoop" in err or "Stream is closed" in err:
                    pass
                else:
                    # 只在debug模式或每若干次打印
                    print(f"  ⚠️  apply_velocity error: {e}")

    # _trigger_replan 已移至 modules/avoidance/replan_trigger.py
    # _follow_global_path_step 已移至 modules/avoidance/path_tracker.py
    # _execute_fallback 已移至 modules/avoidance/fallback_handler.py

    def escape_from_deadlock(self, current_pos: Tuple[float, float, float],
                             local_goal: Tuple[float, float, float],
                             max_speed: float = 3.0,
                             grid: np.ndarray = None,
                             grid_origin: Tuple[float, float] = None) -> bool:
        try:
            # 使用统一的高度计算工具函数
            current_height = get_height_from_position(current_pos)
            
            # 如果高度<0.5m，说明已经撞地，立即上升
            if current_height < 0.5:
                print(f"  🚨 紧急！无人机已撞地（高度{current_height:.2f}m），立即上升！")
                climb_vz = -self.vz_max  # 上升
                with self._velocity_lock:
                    self.api.move_by_velocity(0.0, 0.0, climb_vz, duration=0.5)
                time.sleep(0.1)
                return True
            # 如果高度低于安全高度，上升（AirSim中上升需要负Z速度）
            if current_height < (self.safe_altitude - 1.0):
                climb_vz = -self.vz_max  # 上升
            else:
                climb_vz = self.vz_max  # 下降
            duration = 1.2
            with self._velocity_lock:
                try:
                    self.api.move_by_velocity(0.0, 0.0, float(climb_vz), duration=duration)
                except Exception as e:
                    print("escape_from_deadlock move error:", e)
                    return False
            time.sleep(duration + 0.05)
            return True
        except Exception as e:
            print("escape_from_deadlock exception:", e)
            traceback.print_exc()
        return False
