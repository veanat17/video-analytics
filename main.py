# main.py (ОБНОВЛЕННЫЙ)
import sys
import os
import argparse
from pathlib import Path

# Добавляем текущую папку в путь
sys.path.append(str(Path(__file__).parent))

from core.detector import SmartDetector
from core.processor import VideoProcessor
from core.config import config


def run_cli(video_path=None, folder_path=None, output_dir="output"):
    """Запуск в консольном режиме"""
    print("=" * 50)
    print("   Видеоаналитика v2.0 (CLI Mode)")
    print("=" * 50)
    
    # Инициализация детектора
    print("\n[1/3] Инициализация детектора...")
    detector = SmartDetector()
    
    # Информация о железе
    device_info = detector.get_device_info()
    print(f"\n[INFO] Устройство: {device_info['device']}")
    print(f"[INFO] Модель: {device_info['model_size']}")
    print(f"[INFO] CPU ядер: {device_info['cpu_count']}")
    print(f"[INFO] RAM: {device_info['ram_gb']:.1f}GB")
    
    if device_info['device'] == 'cuda':
        print(f"[INFO] GPU: {device_info['gpu_name']}")
        print(f"[INFO] GPU память: {device_info['gpu_memory_gb']:.1f}GB")
    
    # Инициализация процессора
    print("\n[2/3] Инициализация процессора...")
    processor = VideoProcessor(detector)
    
    # Обработка
    print("\n[3/3] Обработка...")
    
    if video_path:
        # Обработка одного файла
        if not Path(video_path).exists():
            print(f"[ERROR] Файл не найден: {video_path}")
            return
        
        result = processor.process_video(video_path, output_dir)
        print_results(result)
        
    elif folder_path:
        # Обработка папки
        if not Path(folder_path).exists():
            print(f"[ERROR] Папка не найдена: {folder_path}")
            return
        
        result = processor.process_folder(folder_path, output_dir)
        print_folder_results(result)
    
    else:
        # Демо-режим
        test_video = Path("test_video.mp4")
        if test_video.exists():
            print(f"[TEST] Найдено тестовое видео: {test_video}")
            
            output_dir = Path("output") / "test"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            result = processor.process_video(str(test_video), str(output_dir))
            print_results(result)
        else:
            print("[INFO] Тестовое видео не найдено.")
            print("\nИспользование:")
            print("  python main.py --video путь/к/видео.mp4")
            print("  python main.py --folder путь/к/папке")
            print("  python main.py --gui  (запустить графический интерфейс)")


def print_results(result):
    """Вывод результатов обработки файла"""
    print(f"\n{'='*50}")
    print("РЕЗУЛЬТАТЫ ОБРАБОТКИ:")
    print(f"{'='*50}")
    print(f"Видео: {result.get('video', 'N/A')}")
    print(f"Всего кадров: {result.get('total_frames', 0):,}")
    print(f"Обработано кадров: {result.get('processed_frames', 0):,}")
    print(f"Найдено событий: {result.get('events_found', 0)}")
    print(f"Время обработки: {result.get('processing_time', 0):.2f} сек")
    print(f"Скорость: {result.get('fps_processed', 0):.2f} FPS")


def print_folder_results(result):
    """Вывод результатов обработки папки"""
    print(f"\n{'='*50}")
    print("РЕЗУЛЬТАТЫ ОБРАБОТКИ ПАПКИ:")
    print(f"{'='*50}")
    print(f"Обработано видео: {result.get('total_videos', 0)}")
    print(f"Всего событий: {result.get('total_events', 0)}")
    print(f"Общее время: {result.get('total_time', 0):.2f} сек")
    
    # Прогноз vs реальность
    estimated = result.get('estimated_time', 0)
    actual = result.get('total_time', 0)
    if estimated > 0:
        accuracy = (estimated / actual) * 100 if actual > 0 else 0
        print(f"Оценка: {estimated:.1f} сек | Реально: {actual:.1f} сек")
        print(f"Точность прогноза: {accuracy:.1f}%")
    
    # Детали по каждому видео
    print(f"\nДетали по видео:")
    for i, r in enumerate(result.get('results', [])):
        video_name = r.get('video', f'video_{i}')
        events = r.get('events_found', 0)
        time_taken = r.get('processing_time', 0)
        estimated = r.get('estimated_time', 0)
        
        if estimated > 0:
            diff = (time_taken / estimated * 100) if estimated > 0 else 0
            print(f"  {video_name}: {events} событий, {time_taken:.1f} сек "
                  f"(оценка: {estimated:.1f} сек, {diff:.0f}%)")
        else:
            print(f"  {video_name}: {events} событий, {time_taken:.1f} сек")



def run_gui():
    """Запуск графического интерфейса"""
    try:
        from gui.simple_gui import VideoAnalyticsGUI
        
        print("=" * 50)
        print("   Видеоаналитика v2.0 (GUI Mode)")
        print("=" * 50)
        print("\nЗапуск графического интерфейса...")
        
        app = VideoAnalyticsGUI()
        app.run()
        
    except ImportError as e:
        print(f"[ERROR] Не удалось запустить GUI: {e}")
        print("\nВозможно, не установлены зависимости GUI:")
        print("pip install PyQt6")
        print("\nИли используйте консольный режим:")
        print("python main.py --video путь/к/видео.mp4")


def main():
    """Главная функция с аргументами командной строки"""
    parser = argparse.ArgumentParser(description='Видеоаналитика v2.0 - обнаружение людей и автомобилей в видео')
    
    # Аргументы
    parser.add_argument('--video', type=str, help='Путь к видеофайлу')
    parser.add_argument('--folder', type=str, help='Путь к папке с видео')
    parser.add_argument('--output', type=str, default='output', help='Выходная папка (по умолчанию: output)')
    parser.add_argument('--gui', action='store_true', help='Запустить графический интерфейс')
    
    # Настройки детекции
    parser.add_argument('--people', action='store_true', default=True, help='Детектировать людей (по умолчанию: True)')
    parser.add_argument('--cars', action='store_true', help='Детектировать автомобили')
    parser.add_argument('--skip', type=int, default=3, help='Пропуск кадров (по умолчанию: 3)')
    
    args = parser.parse_args()
    
    # Обновляем конфигурацию
    config.detect_people = args.people
    config.detect_cars = args.cars
    config.frame_skip = args.skip
    
    # Определяем режим запуска
    if args.gui:
        run_gui()
    elif args.video:
        run_cli(video_path=args.video, output_dir=args.output)
    elif args.folder:
        run_cli(folder_path=args.folder, output_dir=args.output)
    else:
        # Интерактивный режим
        print("Добро пожаловать в Видеоаналитику v2.0!")
        print("\nВыберите режим:")
        print("1. Графический интерфейс (GUI)")
        print("2. Обработка видеофайла")
        print("3. Обработка папки с видео")
        print("4. Демо-режим (тестовое видео)")
        
        choice = input("\nВаш выбор (1-4): ").strip()
        
        if choice == '1':
            run_gui()
        elif choice == '2':
            video_path = input("Введите путь к видеофайлу: ").strip()
            run_cli(video_path=video_path)
        elif choice == '3':
            folder_path = input("Введите путь к папке с видео: ").strip()
            run_cli(folder_path=folder_path)
        elif choice == '4':
            run_cli()  # Демо-режим
        else:
            print("Неверный выбор. Используйте:")
            print("  python main.py --gui")
            print("  python main.py --video путь/к/видео.mp4")
            print("  python main.py --folder путь/к/папке")


if __name__ == "__main__":
    main()