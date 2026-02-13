# gui/simple_gui.py - ВЕРСИЯ С ОПТИМИЗАЦИЕЙ
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import sys
import os
from pathlib import Path

# Добавляем путь к проекту для импорта
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.detector import SmartDetector
from core.processor import VideoProcessor
from core.config import config
import threading
import time


class VideoAnalyticsGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Видеоаналитика v2.0 - Оптимизированная")
        self.root.geometry("900x700")  # Чуть больше для новых настроек
        
        # Инициализация детектора и процессора
        self.detector = None
        self.processor = None
        
        self._setup_ui()
        self._init_detector()
        
    def _setup_ui(self):
        """Настройка интерфейса с вкладками"""
        # Создаем Notebook (вкладки)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Вкладка 1: Основная
        self.main_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.main_tab, text='Основная')
        self._setup_main_tab()
        
        # Вкладка 2: Оптимизация
        self.optimize_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.optimize_tab, text='Оптимизация')
        self._setup_optimize_tab()
        
    def _setup_main_tab(self):
        """Основная вкладка (как была, но без настроек детекции)"""
        main_frame = ttk.Frame(self.main_tab, padding="10")
        main_frame.pack(fill='both', expand=True)
        
        # Заголовок
        ttk.Label(main_frame, text="Видеоаналитика v2.0", 
                 font=("Arial", 16, "bold")).pack(pady=10)
        
        # Выбор файла
        file_frame = ttk.Frame(main_frame)
        file_frame.pack(fill='x', pady=5)
        
        ttk.Label(file_frame, text="Видеофайл:").pack(side='left')
        self.file_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.file_var, width=50).pack(side='left', padx=5)
        ttk.Button(file_frame, text="Выбрать файл", command=self._select_file).pack(side='left')
        
        # Выбор папки
        folder_frame = ttk.Frame(main_frame)
        folder_frame.pack(fill='x', pady=5)
        
        ttk.Label(folder_frame, text="Или папка с видео:").pack(side='left')
        self.folder_var = tk.StringVar()
        ttk.Entry(folder_frame, textvariable=self.folder_var, width=50).pack(side='left', padx=5)
        ttk.Button(folder_frame, text="Выбрать папку", command=self._select_folder).pack(side='left')
        
        # Чекбоксы для классов (перенесены сюда для удобства)
        classes_frame = ttk.LabelFrame(main_frame, text="Классы для детекции", padding="10")
        classes_frame.pack(fill='x', pady=10)
        
        self.detect_people_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(classes_frame, text="Люди", 
                       variable=self.detect_people_var).pack(side='left', padx=10)
        
        self.detect_cars_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(classes_frame, text="Автомобили", 
                       variable=self.detect_cars_var).pack(side='left', padx=10)
        
        # Прогресс
        progress_frame = ttk.LabelFrame(main_frame, text="Прогресс обработки", padding="10")
        progress_frame.pack(fill='x', pady=10)
        
        self.progress_bar = ttk.Progressbar(progress_frame, mode='indeterminate', length=500)
        self.progress_bar.pack(pady=5)
        
        self.status_label = ttk.Label(progress_frame, text="Готов к работе")
        self.status_label.pack()
        
        self.details_label = ttk.Label(progress_frame, text="")
        self.details_label.pack()
        
        # Кнопки управления
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(pady=10)
        
        self.start_button = ttk.Button(button_frame, text="Начать анализ", 
                                      command=self._start_analysis, state=tk.DISABLED)
        self.start_button.pack(side='left', padx=5)
        
        ttk.Button(button_frame, text="Открыть папку с результатами", 
                  command=self._open_results_folder).pack(side='left', padx=5)
        
        ttk.Button(button_frame, text="Выход", 
                  command=self.root.quit).pack(side='left', padx=5)
        
        # Лог выполнения
        log_frame = ttk.LabelFrame(main_frame, text="Лог выполнения", padding="10")
        log_frame.pack(fill='both', expand=True, pady=10)
        
        self.log_text = tk.Text(log_frame, height=8, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.config(yscrollcommand=scrollbar.set)
        
        self.log_text.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
    def _setup_optimize_tab(self):
        """Вкладка с настройками оптимизации"""
        optimize_frame = ttk.Frame(self.optimize_tab, padding="20")
        optimize_frame.pack(fill='both', expand=True)
        
        # Заголовок
        ttk.Label(optimize_frame, text="Настройки оптимизации скорости", 
                 font=("Arial", 14, "bold")).pack(pady=(0, 20))
        
        # === 1. МОДЕЛЬ YOLO ===
        model_frame = ttk.LabelFrame(optimize_frame, text="1. Размер модели YOLOv8", padding="15")
        model_frame.pack(fill='x', pady=10)
        
        ttk.Label(model_frame, text="Меньше = быстрее, но менее точно").pack(anchor='w')
        
        self.model_var = tk.StringVar(value=config.model_size)
        model_combo = ttk.Combobox(model_frame, textvariable=self.model_var, state='readonly', width=20)
        model_combo['values'] = ('yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt')
        model_combo.pack(pady=5)
        ttk.Label(model_frame, text="Рекомендуется: yolov8n.pt (самая быстрая)").pack(anchor='w')
        
        # === 2. ПРОПУСК КАДРОВ ===
        skip_frame = ttk.LabelFrame(optimize_frame, text="2. Пропуск кадров", padding="15")
        skip_frame.pack(fill='x', pady=10)
        
        ttk.Label(skip_frame, text="Анализировать каждый N-й кадр").pack(anchor='w')
        
        self.skip_var = tk.IntVar(value=config.frame_skip)
        skip_scale = ttk.Scale(skip_frame, from_=1, to=15, variable=self.skip_var, orient='horizontal')
        skip_scale.pack(fill='x', pady=5)
        
        skip_value_frame = ttk.Frame(skip_frame)
        skip_value_frame.pack(fill='x')
        ttk.Label(skip_value_frame, text="Значение:").pack(side='left')
        self.skip_label = ttk.Label(skip_value_frame, textvariable=self.skip_var)
        self.skip_label.pack(side='left', padx=5)
        ttk.Label(skip_value_frame, text="(1 = все кадры, 15 = каждый 15-й)").pack(side='right')
        
        # === 3. ПОРОГ УВЕРЕННОСТИ ===
        conf_frame = ttk.LabelFrame(optimize_frame, text="3. Порог уверенности", padding="15")
        conf_frame.pack(fill='x', pady=10)
        
        ttk.Label(conf_frame, text="Выше = меньше ложных срабатываний, быстрее").pack(anchor='w')
        
        self.conf_var = tk.DoubleVar(value=config.confidence_threshold)
        conf_scale = ttk.Scale(conf_frame, from_=0.1, to=0.9, variable=self.conf_var, orient='horizontal')
        conf_scale.pack(fill='x', pady=5)
        
        conf_value_frame = ttk.Frame(conf_frame)
        conf_value_frame.pack(fill='x')
        ttk.Label(conf_value_frame, text="Значение:").pack(side='left')
        self.conf_label = ttk.Label(conf_value_frame, textvariable=self.conf_var)
        self.conf_label.pack(side='left', padx=5)
        ttk.Label(conf_value_frame, text="(0.1-0.9, рекомендуется 0.5-0.7)").pack(side='right')
        
        # === 4. ПОТОКИ CPU ===
        thread_frame = ttk.LabelFrame(optimize_frame, text="4. Потоки процессора", padding="15")
        thread_frame.pack(fill='x', pady=10)
        
        ttk.Label(thread_frame, text="Сколько ядер CPU использовать").pack(anchor='w')
        
        self.thread_var = tk.IntVar(value=config.num_threads)
        thread_scale = ttk.Scale(thread_frame, from_=1, to=8, variable=self.thread_var, orient='horizontal')
        thread_scale.pack(fill='x', pady=5)
        
        thread_value_frame = ttk.Frame(thread_frame)
        thread_value_frame.pack(fill='x')
        ttk.Label(thread_value_frame, text="Значение:").pack(side='left')
        self.thread_label = ttk.Label(thread_value_frame, textvariable=self.thread_var)
        self.thread_label.pack(side='left', padx=5)
        ttk.Label(thread_value_frame, text=f"(ваш процессор: 4 ядра)").pack(side='right')
        
        # === 5. МАСШТАБ ИЗОБРАЖЕНИЯ ===
        scale_frame = ttk.LabelFrame(optimize_frame, text="5. Масштаб изображения", padding="15")
        scale_frame.pack(fill='x', pady=10)
        
        ttk.Label(scale_frame, text="Уменьшение кадра перед анализом").pack(anchor='w')
        
        self.scale_var = tk.DoubleVar(value=config.image_scale)
        scale_scale = ttk.Scale(scale_frame, from_=0.3, to=1.0, variable=self.scale_var, orient='horizontal')
        scale_scale.pack(fill='x', pady=5)
        
        scale_value_frame = ttk.Frame(scale_frame)
        scale_value_frame.pack(fill='x')
        ttk.Label(scale_value_frame, text="Значение:").pack(side='left')
        self.scale_label = ttk.Label(scale_value_frame, textvariable=self.scale_var)
        self.scale_label.pack(side='left', padx=5)
        ttk.Label(scale_value_frame, text="(1.0 = оригинал, 0.5 = в 2 раза меньше)").pack(side='right')
        
        # === КНОПКА СБРОСА ===
        ttk.Button(optimize_frame, text="Сбросить к настройкам по умолчанию", 
                  command=self._reset_to_default).pack(pady=20)
        
    def _reset_to_default(self):
        """Сбросить все настройки оптимизации к значениям по умолчанию"""
        self.model_var.set("yolov8n.pt")
        self.skip_var.set(3)
        self.conf_var.set(0.5)
        self.thread_var.set(max(1, os.cpu_count() // 2))
        self.scale_var.set(1.0)
        messagebox.showinfo("Сброс", "Настройки сброшены к значениям по умолчанию!")
    
    # ===== ОСТАЛЬНЫЕ МЕТОДЫ (без изменений, кроме _start_analysis) =====
    
    def _init_detector(self):
        """Инициализация детектора в фоновом режиме"""
        self._log("Инициализация детектора YOLOv8...")
        self.progress_bar.start()
        
        def init():
            try:
                self.detector = SmartDetector()
                self.processor = VideoProcessor(self.detector)
                
                device_info = self.detector.get_device_info()
                self._log(f"✅ Детектор инициализирован!")
                self._log(f"   Устройство: {device_info['device']}")
                self._log(f"   Модель: {device_info['model_size']}")
                self._log(f"   CPU ядер: {device_info['cpu_count']}")
                self._log(f"   RAM: {device_info['ram_gb']:.1f} GB")
                
                self.root.after(0, self._on_detector_ready)
            except Exception as e:
                self.root.after(0, lambda: self._on_detector_error(str(e)))
        
        thread = threading.Thread(target=init, daemon=True)
        thread.start()
    
    def _on_detector_ready(self):
        """Когда детектор готов"""
        self.progress_bar.stop()
        self.status_label.config(text="Готов к работе")
        self._log("✅ Система готова к анализу!")
    
    def _on_detector_error(self, error_msg):
        """При ошибке инициализации"""
        self.progress_bar.stop()
        self.status_label.config(text="Ошибка инициализации")
        self._log(f"❌ Ошибка инициализации: {error_msg}", error=True)
        messagebox.showerror("Ошибка", f"Не удалось инициализировать детектор:\n{error_msg}")
    
    def _select_file(self):
        """Выбрать видеофайл"""
        filetypes = [("Видео файлы", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv"), ("Все файлы", "*.*")]
        filename = filedialog.askopenfilename(title="Выберите видеофайл", filetypes=filetypes)
        if filename:
            self.file_var.set(filename)
            self.folder_var.set("")
            self._update_start_button()
    
    def _select_folder(self):
        """Выбрать папку с видео"""
        folder = filedialog.askdirectory(title="Выберите папку с видеофайлами")
        if folder:
            self.folder_var.set(folder)
            self.file_var.set("")
            self._update_start_button()
    
    def _update_start_button(self):
        """Обновить состояние кнопки старта"""
        self.start_button.config(state=tk.NORMAL if self.file_var.get() or self.folder_var.get() else tk.DISABLED)
    
    def _start_analysis(self):
        """Начать анализ с текущими настройками"""
        if not self.detector or not self.processor:
            messagebox.showwarning("Внимание", "Детектор еще не готов!")
            return
        
        # === ВАЖНО: ПРИМЕНЯЕМ ВСЕ НАСТРОЙКИ ИЗ ИНТЕРФЕЙСА ===
        # 1. Базовые настройки из основной вкладки
        config.detect_people = self.detect_people_var.get()
        config.detect_cars = self.detect_cars_var.get()
        
        # 2. Настройки оптимизации из вкладки "Оптимизация"
        config.model_size = self.model_var.get()
        config.frame_skip = self.skip_var.get()
        config.confidence_threshold = self.conf_var.get()
        config.num_threads = self.thread_var.get()
        config.image_scale = self.scale_var.get()
        
        # Логируем примененные настройки
        self._log("=" * 50)
        self._log("ПРИМЕНЕНЫ НАСТРОЙКИ ОПТИМИЗАЦИИ:")
        self._log(f"  Модель: {config.model_size}")
        self._log(f"  Пропуск кадров: {config.frame_skip}")
        self._log(f"  Порог уверенности: {config.confidence_threshold}")
        self._log(f"  Потоки CPU: {config.num_threads}")
        self._log(f"  Масштаб изображения: {config.image_scale}")
        self._log("=" * 50)
        
        # Определяем тип обработки
        video_file = self.file_var.get()
        video_folder = self.folder_var.get()
        
        if video_file:
            self._process_single_file(video_file)
        elif video_folder:
            self._process_folder(video_folder)
    
    def _process_single_file(self, video_path):
        """Обработать один файл"""
        if not os.path.exists(video_path):
            messagebox.showerror("Ошибка", f"Файл не найден:\n{video_path}")
            return
        
        video_name = Path(video_path).stem
        output_dir = Path("output") / video_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self._log(f"Начинаю обработку: {Path(video_path).name}")
        self._log(f"Классы: {config.classes}")
        self._log(f"Выходная папка: {output_dir}")
        
        self.start_button.config(state=tk.DISABLED)
        self.progress_bar.start()
        self.status_label.config(text="Обработка видео...")
        
        def process():
            try:
                start_time = time.time()
                result = self.processor.process_video(video_path, str(output_dir), 
                                                    progress_callback=self._update_progress)
                elapsed = time.time() - start_time
                self.root.after(0, lambda: self._on_processing_complete(result, elapsed))
            except Exception as e:
                self.root.after(0, lambda: self._on_processing_error(str(e)))
        
        thread = threading.Thread(target=process, daemon=True)
        thread.start()
    
    def _process_folder(self, folder_path):
        """Обработать все видео в папке"""
        if not os.path.exists(folder_path):
            messagebox.showerror("Ошибка", f"Папка не найдена:\n{folder_path}")
            return
        
        folder_name = Path(folder_path).name
        output_dir = Path("output") / folder_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self._log(f"Начинаю обработку папки: {folder_path}")
        
        self.start_button.config(state=tk.DISABLED)
        self.progress_bar.start()
        self.status_label.config(text="Обработка папки...")
        
        def process():
            try:
                start_time = time.time()
                result = self.processor.process_folder(folder_path, str(output_dir),
                                                     progress_callback=self._update_progress_folder)
                elapsed = time.time() - start_time
                self.root.after(0, lambda: self._on_folder_processing_complete(result, elapsed))
            except Exception as e:
                self.root.after(0, lambda: self._on_processing_error(str(e)))
        
        thread = threading.Thread(target=process, daemon=True)
        thread.start()
    
    def _update_progress(self, current, total, progress, remaining):
        self.root.after(0, lambda: self._do_update_progress(current, total, progress, remaining))
    
    def _do_update_progress(self, current, total, progress, remaining):
        percent = (current / total * 100) if total > 0 else 0
        self.details_label.config(text=f"Обработано: {current:,}/{total:,} кадров ({percent:.1f}%)")
    
    def _update_progress_folder(self, video_index, total_videos, current_frame, total_frames, progress, remaining):
        self.root.after(0, lambda: self._do_update_progress_folder(
            video_index, total_videos, current_frame, total_frames, progress, remaining))
    
    def _do_update_progress_folder(self, video_index, total_videos, current_frame, total_frames, progress, remaining):
        video_percent = (video_index / total_videos * 100) if total_videos > 0 else 0
        frame_percent = (current_frame / total_frames * 100) if total_frames > 0 else 0
        self.details_label.config(
            text=f"Видео: {video_index}/{total_videos} ({video_percent:.1f}%) | "
                 f"Кадры: {current_frame:,}/{total_frames:,} ({frame_percent:.1f}%)")
    
    def _on_processing_complete(self, result, elapsed_time):
        self.progress_bar.stop()
        self.start_button.config(state=tk.NORMAL)
        events = result.get('events_found', 0)
        fps = result.get('fps_processed', 0)
        self.status_label.config(text=f"Обработка завершена! Найдено событий: {events}")
        self._log(f"✅ Обработка завершена за {elapsed_time:.1f} сек")
        self._log(f"   Скорость: {fps:.1f} FPS")
        if events == 0:
            self._log("⚠️  Событий не обнаружено. Попробуйте снизить порог уверенности.")
    
    def _on_folder_processing_complete(self, result, elapsed_time):
        self.progress_bar.stop()
        self.start_button.config(state=tk.NORMAL)
        total_videos = result.get('total_videos', 0)
        total_events = result.get('total_events', 0)
        self.status_label.config(text=f"Обработка папки завершена! Видео: {total_videos}, Событий: {total_events}")
        self._log(f"✅ Обработка папки завершена за {elapsed_time:.1f} сек")
        self._log(f"   Обработано видео: {total_videos}")
        self._log(f"   Всего событий: {total_events}")
        for i, r in enumerate(result.get('results', [])):
            video_name = r.get('video', f'video_{i}')
            events = r.get('events_found', 0)
            if events > 0:
                self._log(f"   {video_name}: {events} событий")
    
    def _on_processing_error(self, error_msg):
        self.progress_bar.stop()
        self.start_button.config(state=tk.NORMAL)
        self.status_label.config(text="Ошибка обработки")
        self._log(f"❌ Ошибка обработки: {error_msg}", error=True)
        messagebox.showerror("Ошибка обработки", error_msg)
    
    def _open_results_folder(self):
        output_path = Path("output")
        if output_path.exists():
            os.startfile(output_path.resolve())
        else:
            messagebox.showinfo("Информация", "Папка с результатами еще не создана.")
    
    def _log(self, message, error=False):
        timestamp = time.strftime("%H:%M:%S")
        tag = "ERROR" if error else "INFO"
        self.log_text.insert(tk.END, f"[{timestamp}] [{tag}] {message}\n")
        self.log_text.see(tk.END)
        if error:
            start_idx = self.log_text.index("end-2l")
            end_idx = self.log_text.index("end-1l")
            self.log_text.tag_add("error", start_idx, end_idx)
            self.log_text.tag_config("error", foreground="red")
        self.root.update_idletasks()
    
    def run(self):
        self.root.mainloop()