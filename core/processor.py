# core/processor.py
import cv2
import os
from pathlib import Path
from typing import Optional, Callable
import time
from tqdm import tqdm
import numpy as np

from .detector import SmartDetector
from .config import config


class VideoProcessor:
    """Обработчик видеофайлов"""
    
    def __init__(self, detector: SmartDetector, config_obj=None):
        self.detector = detector
        self.config = config_obj or config
        self.buffer = []  # Буфер для пре-записи
        
    def process_video(
        self,
        video_path: str,
        output_dir: str,
        progress_callback: Optional[Callable] = None
    ) -> dict:
        """
        Обработать один видеофайл
        
        Returns:
            Словарь с результатами обработки
        """
        print(f"[INFO] Обработка: {Path(video_path).name}")
        
        # Открываем видео
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {'error': f'Не удалось открыть видео: {video_path}'}
        
        # Получаем информацию о видео
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"[INFO] Разрешение: {width}x{height}, FPS: {fps:.1f}, Кадров: {total_frames}")
        
        # Создаем выходную папку
        os.makedirs(output_dir, exist_ok=True)
        
        # Переменные для обработки
        frame_count = 0
        event_count = 0
        motion_frames = []
        in_motion = False
        frames_since_motion = 0
        
        start_time = time.time()
        
        # Прогресс-бар
        pbar = tqdm(total=total_frames, desc="Обработка кадров")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            pbar.update(1)
            
            # Обновляем прогресс
            if progress_callback and frame_count % 10 == 0:
                elapsed = time.time() - start_time
                progress = frame_count / total_frames
                if progress > 0:
                    remaining = elapsed / progress - elapsed
                    progress_callback(frame_count, total_frames, progress, remaining)
            
            # Пропускаем кадры
            if frame_count % self.config.frame_skip != 0:
                continue
            
            # Добавляем в буфер (пре-запись)
            self.buffer.append(frame.copy())
            if len(self.buffer) > self.config.pre_record_frames:
                self.buffer.pop(0)
            
            # Детекция
            results = self.detector.detect(frame)
            has_objects = results and results.get('has_objects', False)
            
            if has_objects:
                if not in_motion:
                    # Начало события - берем буфер
                    motion_frames = self.buffer.copy()
                    in_motion = True
                frames_since_motion = 0
                
                # Добавляем текущий кадр
                motion_frames.append(frame)
                
                # Отладочная визуализация
                if event_count == 0:  # Только для первого события
                    frame_with_boxes = self.detector.draw_detections(frame, results)
                    debug_path = os.path.join(output_dir, "debug_frame.jpg")
                    cv2.imwrite(debug_path, frame_with_boxes)
                    
            elif in_motion:
                frames_since_motion += 1
                motion_frames.append(frame)
                
                # Завершаем событие если долго нет детекций
                if frames_since_motion > self.config.post_record_frames:
                    self._save_event(motion_frames, video_path, event_count, output_dir)
                    event_count += 1
                    motion_frames = []
                    in_motion = False
        
        # Если событие не завершилось
        if motion_frames:
            self._save_event(motion_frames, video_path, event_count, output_dir)
            event_count += 1
        
        # Закрываем
        cap.release()
        pbar.close()
        
        elapsed = time.time() - start_time
        return {
            'video': Path(video_path).name,
            'total_frames': total_frames,
            'processed_frames': frame_count,
            'events_found': event_count,
            'processing_time': elapsed,
            'fps_processed': frame_count / elapsed if elapsed > 0 else 0
        }
    
    def _save_event(self, frames: list, video_path: str, event_num: int, output_dir: str):
        """Сохранить событие как видеофайл"""
        if not frames:
            return
        
        base_name = Path(video_path).stem
        output_path = os.path.join(output_dir, f"{base_name}_event_{event_num:03d}.mp4")
        
        # Параметры видео
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, self.config.output_fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        print(f"[INFO] Сохранено событие: {Path(output_path).name}")
    
    def process_folder(
        self,
        folder_path: str,
        output_dir: str,
        progress_callback: Optional[Callable] = None
    ) -> dict:
        """Обработать все видео в папке"""
        # Находим видеофайлы
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(list(Path(folder_path).rglob(f"*{ext}")))
        
        if not video_files:
            return {'error': 'Видеофайлы не найдены'}
        
        print(f"[INFO] Найдено видеофайлов: {len(video_files)}")
        
        # Обрабатываем каждый файл
        results = []
        total_start = time.time()
        
        for i, video_file in enumerate(video_files):
            print(f"\n[INFO] Обработка {i+1}/{len(video_files)}: {video_file.name}")
            
            # Вложенная папка для каждого видео
            video_output_dir = os.path.join(output_dir, video_file.stem)
            
            result = self.process_video(
                str(video_file),
                video_output_dir,
                lambda current, total, progress, remaining: (
                    progress_callback(i, len(video_files), current, total, progress, remaining)
                    if progress_callback else None
                )
            )
            
            results.append(result)
        
        total_time = time.time() - total_start
        
        return {
            'total_videos': len(video_files),
            'total_events': sum(r.get('events_found', 0) for r in results),
            'total_time': total_time,
            'results': results
        }