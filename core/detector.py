# core/detector.py
import torch
from ultralytics import YOLO
import psutil
from typing import Optional, List
import cv2
import numpy as np

from .config import config


class SmartDetector:
    """Умный детектор с автоопределением железа"""
    
    def __init__(self, config_obj=None):
        self.config = config_obj or config
        self.device = self._auto_detect_device()
        self.model = self._load_model()
        
    def _auto_detect_device(self) -> str:
        """Автоматически определить лучшее устройство"""
        if torch.cuda.is_available():
            return 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'  # Apple Silicon
        else:
            return 'cpu'
    
    def _select_model_size(self) -> str:
        """Выбрать размер модели под доступные ресурсы"""
        if not self.config.auto_model_selection:
            return self.config.model_size
        
        # Анализируем железо
        ram_gb = psutil.virtual_memory().total / (1024**3)
        cpu_cores = psutil.cpu_count(logical=False)
        
        print(f"[INFO] RAM: {ram_gb:.1f}GB, CPU cores: {cpu_cores}")
        
        if ram_gb >= 16 and cpu_cores >= 8:
            return 'yolov8m.pt'  # Medium - для мощных ПК
        elif ram_gb >= 8 and cpu_cores >= 4:
            return 'yolov8s.pt'  # Small - для средних ПК
        else:
            return 'yolov8n.pt'  # Nano - для слабых ПК
    
    def _load_model(self) -> YOLO:
        """Загрузить модель YOLOv8"""
        model_size = self._select_model_size()
        print(f"[INFO] Загружаем модель: {model_size} на {self.device}")
        
        # Загрузка модели (автоскачивание при первом запуске)
        model = YOLO(model_size)
        model.to(self.device)
        model.fuse()  # Оптимизация для инференса
        
        # Настройка параметров
        model.overrides['conf'] = self.config.confidence_threshold
        model.overrides['iou'] = self.config.iou_threshold
        model.overrides['verbose'] = False
        
        return model
    
    def detect(self, frame: np.ndarray, classes: Optional[List[int]] = None) -> Optional[dict]:
        """
        Детектировать объекты на кадре
        
        Args:
            frame: Кадр видео (BGR)
            classes: Список классов для детекции (None = все)
        
        Returns:
            Словарь с результатами или None
        """
        if classes is None:
            classes = self.config.classes
        
        if not classes:  # Если пустой список классов
            return None
        
        try:
            # === ОПТИМИЗАЦИЯ: Изменение размера кадра ===
            if hasattr(self.config, 'image_scale') and self.config.image_scale < 1.0:
                scale = self.config.image_scale
                if scale > 0.1:  # Защита от слишком маленьких значений
                    h, w = frame.shape[:2]
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    # Используем INTER_AREA для уменьшения - лучше всего для детекции
                    frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            # ============================================
            # YOLOv8 ожидает BGR, но сам конвертирует в RGB
            results = self.model(frame, classes=classes, verbose=False)
            
            if results and len(results) > 0:
                result = results[0]
                return {
                    'boxes': result.boxes if hasattr(result, 'boxes') else None,
                    'names': result.names if hasattr(result, 'names') else None,
                    'speed': result.speed if hasattr(result, 'speed') else None,
                    'has_objects': len(result.boxes) > 0 if result.boxes else False
                }
        except Exception as e:
            print(f"[ERROR] Ошибка детекции: {e}")
        
        return None
    
    def draw_detections(self, frame: np.ndarray, results: dict) -> np.ndarray:
        """Нарисовать bounding boxes на кадре"""
        if not results or not results.get('boxes'):
            return frame
        
        frame_copy = frame.copy()
        
        for box in results['boxes']:
            # Координаты
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            
            # Цвет и текст
            color = (0, 255, 0)  # Зеленый
            label = f"{results['names'][cls]} {conf:.2f}"
            
            # Рисуем прямоугольник
            cv2.rectangle(frame_copy, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # Текст с фоном
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                frame_copy, 
                (int(x1), int(y1) - text_height - 4),
                (int(x1) + text_width, int(y1)),
                color, -1
            )
            cv2.putText(
                frame_copy, label, (int(x1), int(y1) - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )
        
        return frame_copy
    
    def get_device_info(self) -> dict:
        """Получить информацию об устройстве"""
        info = {
            'device': self.device,
            'model_size': self._select_model_size(),
            'cuda_available': torch.cuda.is_available(),
            'cpu_count': psutil.cpu_count(),
            'ram_gb': psutil.virtual_memory().total / (1024**3)
        }
        
        if self.device == 'cuda':
            info['gpu_name'] = torch.cuda.get_device_name(0)
            info['gpu_memory_gb'] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        
        return info