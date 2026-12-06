"""
统一日志管理模块
使用Python logging模块替代print语句，支持日志级别和文件输出
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


class DroneLogger:
    """无人机系统日志管理器"""
    
    _instance: Optional['DroneLogger'] = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if DroneLogger._initialized:
            return
        
        self.logger = logging.getLogger('drone_system')
        self.logger.setLevel(logging.DEBUG)
        
        # 避免重复添加handler
        if not self.logger.handlers:
            # 控制台handler（INFO级别）
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            # 确保控制台输出使用UTF-8编码
            if hasattr(sys.stdout, 'reconfigure'):
                try:
                    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
                except:
                    pass
            console_format = logging.Formatter(
                '%(asctime)s [%(levelname)s] %(message)s',
                datefmt='%H:%M:%S'
            )
            console_handler.setFormatter(console_format)
            self.logger.addHandler(console_handler)
        
        DroneLogger._initialized = True
    
    def setup_file_logging(self, log_dir: Path, log_level: int = logging.DEBUG):
        """
        设置文件日志
        
        Args:
            log_dir: 日志目录
            log_level: 日志级别
        """
        if not log_dir:
            return
        
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成日志文件名（带时间戳）
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_dir / f'drone_system_{timestamp}.log'
        
        # 文件handler（DEBUG级别）
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_format = logging.Formatter(
            '%(asctime)s [%(levelname)s] [%(name)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)
        self.logger.addHandler(file_handler)
        
        self.logger.info(f"日志文件已创建: {log_file}")
    
    def debug(self, msg, *args, **kwargs):
        """DEBUG 级别；支持与标准 logging 相同的 % 格式化：debug(\"a %s\", x)。"""
        self.logger.debug(msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        self.logger.info(msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        self.logger.warning(msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        self.logger.error(msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs):
        self.logger.critical(msg, *args, **kwargs)


# 全局日志实例
_logger_instance: Optional[DroneLogger] = None


def get_logger() -> DroneLogger:
    """获取全局日志实例"""
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = DroneLogger()
    return _logger_instance


def setup_logging(log_dir: Optional[Path] = None, log_level: int = logging.DEBUG):
    """
    设置日志系统
    
    Args:
        log_dir: 日志目录（如果为None则不创建文件日志）
        log_level: 日志级别
    """
    logger = get_logger()
    logger.setup_file_logging(log_dir, log_level)
