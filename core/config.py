# core/config.py
import multiprocessing
from dataclasses import dataclass, field
from typing import List

@dataclass
class AppConfig:
    """Конфигурация приложения с оптимизацией"""
    
    # === ОПТИМИЗАЦИЯ: НАСТРОЙКИ СКОРОСТИ ===
    # 1. Размер модели
    model_size: str = "yolov8n.pt"  # nano (быстрее всего), small, medium, large
    
    # 2. Пропуск кадров
    frame_skip: int = 3  # Анализировать каждый N-й кадр (1 = все кадры)
    
    # 3. Порог уверенности
    confidence_threshold: float = 0.5  # 0.1-0.9 (выше = строже, быстрее)
    
    # 4. Количество потоков CPU
    num_threads: int = field(default_factory=lambda: max(1, multiprocessing.cpu_count() // 2))
    
    # 5. Масштаб изображения (НОВАЯ ОПЦИЯ)
    image_scale: float = 1.0  # 0.3-1.0 (меньше = быстрее, но меньше точность)
    
    # === БАЗОВЫЕ НАСТРОЙКИ ===
    auto_model_selection: bool = False  # Отключаем авто-выбор, т.к. теперь есть ползунок
    detect_people: bool = True
    detect_cars: bool = False
    detect_buses: bool = False
    detect_trucks: bool = False
    iou_threshold: float = 0.45
    pre_record_frames: int = 30
    post_record_frames: int = 30
    output_fps: int = 12
    use_half_precision: bool = False
    
    @property
    def classes(self) -> List[int]:
        """Получить список классов для детекции"""
        classes = []
        if self.detect_people:
            classes.append(0)
        if self.detect_cars:
            classes.append(2)
        if self.detect_buses:
            classes.append(5)
        if self.detect_trucks:
            classes.append(7)
        return classes
    
    def update_from_dict(self, config_dict: dict):
        """Обновить конфиг из словаря"""
        for key, value in config_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)

# Глобальная конфигурация
config = AppConfig()