"""
配置类
提供系统配置的默认值和访问接口
"""

from typing import Dict, Any


class Config(dict):
    """系统配置类（继承dict以兼容字典访问）"""
    
    def __init__(self):
        """初始化默认配置"""
        super().__init__()
        self.update({
            'avoidance': {
                'sensor_update_rate': 10.0,
                'safety_distance': 2.0,
                'max_velocity': 5.0,
                'max_acceleration': 2.0,
            },
            'navigation': {
                'waypoint_tolerance': 2.0,
                'max_waypoint_distance': 50.0,
            },
            'vision': {
                'detection_confidence': 0.25,
                'max_detection_distance': 100.0,
            }
        })
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值（支持嵌套键，如 'avoidance.sensor_update_rate'）
        
        Args:
            key: 配置键，支持点号分隔的嵌套键
            default: 默认值
        
        Returns:
            配置值
        """
        # 如果key包含点号，尝试嵌套访问
        if '.' in key:
            keys = key.split('.')
            value = dict(self)
            
            for k in keys:
                if isinstance(value, dict):
                    value = value.get(k)
                    if value is None:
                        return default
                else:
                    return default
            
            return value if value is not None else default
        else:
            # 普通字典访问
            return super().get(key, default)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return dict(self)
