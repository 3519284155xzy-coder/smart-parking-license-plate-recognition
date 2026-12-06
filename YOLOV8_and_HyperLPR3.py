import cv2
import numpy as np


def _imread_unicode(path):
    """读取图片，兼容中文路径（Windows 下 cv2.imread 对中文路径会失败）。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return cv2.imread(path)
import os
from ultralytics import YOLO
import builtins as _builtins  # 控制台输出控制

# ========== 控制台输出：默认静默，仅在需要时开启 ==========
VERBOSE = False

def set_verbose(enabled: bool) -> None:
    """设置本算法模块的控制台输出是否详细。默认关闭。"""
    global VERBOSE, print
    VERBOSE = bool(enabled)
    print = _builtins.print if VERBOSE else (lambda *args, **kwargs: None)

# 默认静默
print = (lambda *args, **kwargs: None)
"""将 hyperlpr3 的导入延迟到运行时，避免首次下载模型时出现文件占用冲突"""
from project_utils import write_temporary_image

class LicensePlateDetector:
    def __init__(self):
        """初始化车牌检测器"""
        # 加载车牌定位模型
        self.plate_model = YOLO("model/LP_Localization.pt")

        # 初始化HyperLPR3（延迟导入并带重试）
        self.lpr_module = None
        self.catcher = None
        self._init_hyperlpr_with_retry()

        # 默认参数（可被 CLI 覆盖）
        # 简化：不再输出调试/保存ROI
        self.use_color_mask = False      # 默认关闭颜色掩膜，避免过裁导致误识
        self.detection_threshold = 0.15  # 定位阈值
        self.recognition_threshold = 0.3 # 识别阈值（降低阈值，提高识别率）
        self.min_plate_height = 240      # 识别前放大到的最小高度（回到更稳的240）
        self.debug = False               # 默认关闭调试输出，避免生成调试文件

        print("模型加载完成！")

    def _init_hyperlpr_with_retry(self, max_retries: int = 3, retry_delay_seconds: float = 1.5) -> None:
        """初始化 hyperlpr3。

        hyperlpr3 主要支持 Windows/Linux，macOS（Apple Silicon）上往往无法安装。
        因此：Windows 上未安装时自动 pip 安装并重试；macOS/Linux 上跳过自动安装，
        降级为“仅 YOLO 定位、不识别文字”，避免每次初始化都卡在 pip install 上。
        """
        import importlib

        def _load():
            self.lpr_module = importlib.import_module("hyperlpr3")
            self.catcher = getattr(self.lpr_module, "LicensePlateCatcher")()

        try:
            _load()
            print("HyperLPR3 加载成功")
            return
        except ImportError:
            pass
        except Exception:
            pass

        # hyperlpr3 未安装：非 Windows 平台直接降级，不尝试自动安装
        import platform
        if platform.system() != "Windows":
            print("hyperlpr3 未安装，当前系统不支持自动安装；该算法将只做车牌定位，无法识别文字。")
            self.lpr_module = None
            self.catcher = None
            return

        # Windows：自动安装并重试
        for _ in range(max_retries):
            try:
                import subprocess
                import sys
                result = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "hyperlpr3"],
                    capture_output=True, text=True, timeout=300,
                )
                if result.returncode == 0:
                    importlib.invalidate_caches()
                    _load()
                    print("HyperLPR3 加载成功")
                    return
                print(f"hyperlpr3 安装失败: {result.stderr}")
            except Exception as install_error:
                print(f"自动安装 hyperlpr3 失败: {install_error}")
            import time as _time
            _time.sleep(retry_delay_seconds)

        self.lpr_module = None
        self.catcher = None
        print("hyperlpr3 无法加载，该算法将只做车牌定位，无法识别文字。")

    def refine_plate_roi_by_blue(self, plate_roi_bgr):
        """蓝牌掩膜收紧，失败返回原ROI。"""
        try:
            if plate_roi_bgr is None or plate_roi_bgr.size == 0:
                return plate_roi_bgr
            hsv = cv2.cvtColor(plate_roi_bgr, cv2.COLOR_BGR2HSV)
            lower_blue = np.array([90, 60, 60])
            upper_blue = np.array([140, 255, 255])
            mask = cv2.inRange(hsv, lower_blue, upper_blue)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return plate_roi_bgr
            best = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(best)
            if w * h < 200:
                return plate_roi_bgr
            ratio = w / float(h)
            if 2.0 <= ratio <= 7.0:
                return plate_roi_bgr[y:y+h, x:x+w]
            return plate_roi_bgr
        except Exception:
            return plate_roi_bgr

    def refine_plate_roi_by_green(self, plate_roi_bgr):
        """绿牌掩膜收紧，失败返回原ROI。"""
        try:
            if plate_roi_bgr is None or plate_roi_bgr.size == 0:
                return plate_roi_bgr
            hsv = cv2.cvtColor(plate_roi_bgr, cv2.COLOR_BGR2HSV)
            lower = np.array([35, 60, 60])
            upper = np.array([85, 255, 255])
            mask = cv2.inRange(hsv, lower, upper)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return plate_roi_bgr
            best = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(best)
            if w * h < 200:
                return plate_roi_bgr
            ratio = w / float(h)
            if 2.0 <= ratio <= 7.0:
                return plate_roi_bgr[y:y+h, x:x+w]
            return plate_roi_bgr
        except Exception:
            return plate_roi_bgr

    def _clean_plate_text(self, text):
        """清理车牌文字，只保留车牌号码相关字符"""
        if not text:
            return text

        # 定义有效的车牌字符（省份简称 + 字母 + 数字）
        valid_chars = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼ABCDEFGHJKLMNPQRSTUVWXYZ0123456789·-"

        # 只保留有效字符
        filtered_text = ''.join([c for c in text if c in valid_chars])

        # 去掉分隔符
        cleaned_text = filtered_text.replace('·', '').replace('-', '').replace(' ', '')

        # 如果直接验证失败，尝试从文本中提取车牌模式
        if not self._validate_plate_number(cleaned_text):
            # 尝试提取车牌模式：省份简称 + 字母 + 数字
            import re
            # 匹配车牌模式：省份简称 + 字母 + 数字组合
            plate_pattern = r'[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9]{4,6}'
            matches = re.findall(plate_pattern, cleaned_text)
            if matches:
                # 选择最长的匹配结果
                best_match = max(matches, key=len)
                if self._validate_plate_number(best_match):
                    print(f"原始识别: {text} -> 提取车牌: {best_match}")
                    return best_match

        # 验证是否为有效车牌格式
        if self._validate_plate_number(cleaned_text):
            print(f"原始识别: {text} -> 清理后: {cleaned_text}")
            return cleaned_text
        else:
            print(f"原始识别: {text} -> 无效车牌格式，返回空")
            return ""

    def _validate_plate_number(self, text):
        """验证车牌号码格式是否合理"""
        if len(text) < 5 or len(text) > 8:
            return False

        # 检查是否包含数字
        has_digit = any(c.isdigit() for c in text)
        if not has_digit:
            return False

        # 检查数字部分是否合理（通常车牌数字部分在2-6位）
        digits = ''.join(c for c in text if c.isdigit())
        if len(digits) < 2 or len(digits) > 6:
            return False

        # 检查字母部分是否合理
        letters = ''.join(c for c in text if c.isalpha())
        if len(letters) > 4:
            return False

        return True

    def normalize_plate_type(self, plate_type_value):
        """将来自不同来源的车牌类型规范为中文：蓝牌/绿牌/空串。
        兼容 hyperlpr3 可能返回的 0/1 或字符串标记。
        """
        try:
            v = str(plate_type_value).strip().lower()
        except Exception:
            return ''
        blue_keys = {'0', 'blue', 'blue_single', '蓝', '普通蓝牌'}
        green_keys = {'1', 'green', 'green_new', '新能源', '绿'}
        if v in blue_keys:
            return '蓝牌'
        if v in green_keys:
            return '绿牌'
        return ''

    def detect_plates_directly(self, image):
        """直接在整张图片中检测车牌"""
        plate_detections = []

        # 使用车牌定位模型直接检测
        plate_results = self.plate_model(image)
        if plate_results and plate_results[0].boxes is not None:
            boxes = plate_results[0].boxes
            confidences = boxes.conf.cpu().numpy()

            for i, conf in enumerate(confidences):
                if conf > 0.3:  # 使用与PaddleOCR一致的置信度阈值
                    box = boxes.xyxy[i].cpu().numpy().astype(int)
                    plate_detections.append({
                        'box': box,
                        'confidence': float(conf),
                        'model': 'plate'
                    })
                    print(f"检测到车牌，置信度: {conf:.3f}")

        return plate_detections


    def detect_plate_color(self, plate_bgr):
        """简易车牌颜色检测：返回 蓝牌/绿牌/黄牌/未知。避免返回空字符串导致界面不显示。"""
        try:
            hsv = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2HSV)
            blue = cv2.inRange(hsv, (90, 60, 60), (140, 255, 255))
            green = cv2.inRange(hsv, (35, 60, 60), (85, 255, 255))
            yellow = cv2.inRange(hsv, (15, 60, 60), (35, 255, 255))
            areas = {
                '蓝牌': int(np.sum(blue) // 255),
                '绿牌': int(np.sum(green) // 255),
                '黄牌': int(np.sum(yellow) // 255)
            }
            color = max(areas, key=areas.get)
            return color if areas[color] >= 50 else '未知'
        except Exception:
            return '未知'

    # 已移除：未被基础赛主程序调用的直接车牌定位方法

    def recognize_license_plate(self, plate_image):
        """
        识别：从车牌区域图像中识别出具体字符
        返回：识别结果和置信度
        """
        # hyperlpr3 未加载（例如 macOS 上无法安装）时，直接返回空，避免 NoneType 崩溃
        if self.catcher is None:
            return []
        try:
            if self.debug:
                print(f"开始识别车牌，输入图像尺寸: {plate_image.shape}")

            # 使用HyperLPR3识别车牌（类 API：LicensePlateCatcher.pipeline）
            # 尝试直接传入BGR；若为空再尝试RGB放大后的输入
            bgr = plate_image.astype(np.uint8)
            results = self.catcher.pipeline(bgr)
            if self.debug:
                print(f"第一次尝试BGR输入，结果数量: {len(results) if results else 0}")

            if not results:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                target_h = self.min_plate_height if h < self.min_plate_height else h
                scale = target_h / float(h)
                rgb_up = cv2.resize(rgb, (int(w * scale), target_h), interpolation=cv2.INTER_CUBIC)
                results = self.catcher.pipeline(rgb_up)
                if self.debug:
                    print(f"第二次尝试RGB放大输入，结果数量: {len(results) if results else 0}")

            if not results:
                # 再尝试列表输入 & 更大尺寸
                h, w = bgr.shape[:2]
                target_h2 = 320 if h < 320 else h
                scale2 = target_h2 / float(h)
                bgr_up = cv2.resize(bgr, (int(w * scale2), target_h2), interpolation=cv2.INTER_CUBIC)
                try:
                    results = self.catcher.pipeline([bgr_up])
                except Exception:
                    results = self.catcher.pipeline(bgr_up)
                if self.debug:
                    print(f"第三次尝试BGR放大输入，结果数量: {len(results) if results else 0}")

                if self.debug and not results:
                    try:
                        os.makedirs('tmp_plates', exist_ok=True)
                        cv2.imwrite(os.path.join('tmp_plates', 'debug_rgb_up.jpg'), cv2.cvtColor(rgb_up, cv2.COLOR_RGB2BGR))
                        cv2.imwrite(os.path.join('tmp_plates', 'debug_bgr_up.jpg'), bgr_up)
                        print("已保存调试图像到 tmp_plates/ 目录")
                    except Exception as e:
                        print(f"保存调试图像失败: {e}")

            if results:
                if self.debug:
                    print(f"HyperLPR3 返回结果: {results}")

                # 兼容多种返回结构
                def _get(obj, *names, default=None):
                    for n in names:
                        if isinstance(obj, dict) and n in obj:
                            return obj[n]
                        if hasattr(obj, n):
                            return getattr(obj, n)
                        if isinstance(obj, (list, tuple)):
                            # 常见结构: [text, score] 或 (text, score)
                            if n in ("text", "plate") and len(obj) >= 1 and isinstance(obj[0], str):
                                return obj[0]
                            if n in ("confidence", "score") and len(obj) >= 2 and isinstance(obj[1], (int, float)):
                                return float(obj[1])
                    return default

                # 特殊处理 HyperLPR3 的返回格式: [['text', confidence, type, bbox]]
                if isinstance(results, list) and len(results) > 0:
                    if isinstance(results[0], list) and len(results[0]) >= 2:
                        # 直接处理 HyperLPR3 格式
                        best_result = results[0]  # 取第一个结果
                        best_text = str(best_result[0]) if len(best_result) > 0 else ''
                        best_conf = float(best_result[1]) if len(best_result) > 1 else 0.0
                        best_type = str(best_result[2]) if len(best_result) > 2 else ''
                    else:
                        # 回退到通用解析
                        def _score(obj):
                            return _get(obj, 'confidence', 'score', default=0.0) or 0.0
                        best = max(results, key=_score)
                        best_text = _get(best, 'text', 'plate', default='')
                        best_conf = float(_score(best))
                        best_type = _get(best, 'plate_type', 'type', default='')
                else:
                    # 回退到通用解析
                    def _score(obj):
                        return _get(obj, 'confidence', 'score', default=0.0) or 0.0
                    best = max(results, key=_score)
                    best_text = _get(best, 'text', 'plate', default='')
                    best_conf = float(_score(best))
                    best_type = _get(best, 'plate_type', 'type', default='')

                if self.debug:
                    print(f"最佳结果: 文本='{best_text}', 置信度={best_conf}, 类型='{best_type}'")
                    print(f"识别阈值: {self.recognition_threshold}")

                if best_conf > self.recognition_threshold and best_text:
                    # 清理车牌文字，去掉不需要的字符
                    cleaned_text = self._clean_plate_text(best_text)
                    if self.debug:
                        print(f"识别成功: {best_text} -> 清理后: {cleaned_text}")
                    return {
                        'text': cleaned_text,
                        'confidence': best_conf,
                        'plate_type': self.normalize_plate_type(best_type)
                    }
                else:
                    if self.debug:
                        print(f"识别失败: 置信度{best_conf} <= 阈值{self.recognition_threshold} 或文本为空")
            else:
                if self.debug:
                    print("HyperLPR3 未返回任何结果")

            return None

        except Exception as e:
            print(f"识别错误: {e}")
            return None

    def preprocess_plate_image(self, plate_image):
        """
        预处理车牌图像以提高识别准确率
        """
        try:
            # 保持为3通道BGR，避免识别器报错
            if plate_image is None or plate_image.size == 0:
                return plate_image
            if len(plate_image.shape) == 2:
                # 灰度转BGR
                gray = plate_image
                bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                bgr = plate_image

            # 调整大小
            height, width = bgr.shape[:2]
            if width < 160:  # 如果图像太小，放大
                scale = 160 / float(width)
                new_width = int(width * scale)
                new_height = int(height * scale)
                bgr = cv2.resize(bgr, (new_width, new_height))

            # 直方图均衡化
            # 轻度去噪
            bgr = cv2.GaussianBlur(bgr, (3, 3), 0)

            return bgr

        except Exception as e:
            print(f"预处理错误: {e}")
            return plate_image

    def process_image(self, image_path):
        """
        处理单张图像：直接定位+识别
        返回：检测结果列表
        """
        # 读取图像
        image = _imread_unicode(image_path)
        if image is None:
            print(f"无法读取图像: {image_path}")
            return []

        # 1) 直接检测车牌
        plate_detections = self.detect_plates_directly(image)
        if not plate_detections:
            return [{
                'box': None,
                'detection_confidence': 0.0,
                'text': '未检测到车牌',
                'recognition_confidence': 0.0,
                'plate_type': '',
                'plate_image': None
            }]

        # 选择置信度最高的车牌
        best_plate = max(plate_detections, key=lambda x: x['confidence'])
        plate_boxes = [best_plate]
        results = []

        # 2) 识别
        for plate_info in plate_boxes:
            box = plate_info['box']
            detection_conf = plate_info['confidence']

            # 直接使用检测框坐标
            x1, y1, x2, y2 = box
            plate_roi = image[y1:y2, x1:x2]
            if self.use_color_mask:
                # 自动判断蓝/绿占比，优先使用占比大的颜色掩膜
                try:
                    hsv = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2HSV)
                    blue = cv2.inRange(hsv, (90,60,60), (140,255,255))
                    green = cv2.inRange(hsv, (35,60,60), (85,255,255))
                    blue_area = int(np.sum(blue) // 255)
                    green_area = int(np.sum(green) // 255)
                    if green_area >= blue_area:
                        plate_roi = self.refine_plate_roi_by_green(plate_roi)
                    else:
                        plate_roi = self.refine_plate_roi_by_blue(plate_roi)
                except Exception:
                    pass

            # 预处理车牌图像（保持3通道BGR）
            processed_plate = self.preprocess_plate_image(plate_roi)

            # 识别车牌文字（若首次失败，锐化+放大后重试一次）
            recognition_result = self.recognize_license_plate(processed_plate)
            if not recognition_result and processed_plate is not None and processed_plate.size:
                try:
                    # 轻度锐化
                    kernel = np.array([[0, -1, 0],
                                       [-1, 5, -1],
                                       [0, -1, 0]], dtype=np.float32)
                    sharpen = cv2.filter2D(processed_plate, -1, kernel)
                    upscale = cv2.resize(sharpen, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                    recognition_result = self.recognize_license_plate(upscale)
                except Exception:
                    pass

            # 无论识别是否成功，都返回检测框
            if recognition_result:
                text = recognition_result['text']
                rec_conf = recognition_result['confidence']
                # 识别结果可能不含类型，使用颜色检测补全；兜底“未知”
                plate_type_raw = recognition_result.get('plate_type') or self.detect_plate_color(plate_roi)
                plate_type = self.normalize_plate_type(plate_type_raw) or self.detect_plate_color(plate_roi) or '未知'
            else:
                text = ''
                rec_conf = 0.0
                plate_type = self.detect_plate_color(plate_roi) or '未知'
            result = {
                'box': [x1, y1, x2, y2],
                'detection_confidence': float(detection_conf),
                'text': text,
                'recognition_confidence': float(rec_conf),
                'plate_type': plate_type,
                'plate_image': plate_roi
            }
            results.append(result)

        return results

    # 兼容主页面的调用：与第一种算法同名接口
    def enhanced_plate_rectification(self, plate_roi, target_height=240):
        """
        增强的车牌矫正函数：基于YOLOv8定位结果进行精确轮廓检测和仿射变换矫正
        """
        try:
            print("开始增强车牌矫正...")

            if plate_roi is None or plate_roi.size == 0:
                print("输入图像为空")
                return None

            h, w = plate_roi.shape[:2]
            print(f"输入车牌ROI尺寸: {w}x{h}")

            # 如果图像太小，先放大
            if h < 60 or w < 150:
                scale_factor = max(240 / h, 600 / w)
                new_w = int(w * scale_factor)
                new_h = int(h * scale_factor)
                plate_roi = cv2.resize(plate_roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                print(f"放大后尺寸: {new_w}x{new_h}")
                h, w = new_h, new_w

            # 1. 首先检查车牌是否已经足够正，如果已经很正就不需要矫正
            aspect_ratio = w / h

            print(f"车牌尺寸: {w}x{h}, 长宽比: {aspect_ratio:.2f}")

            # 更宽松的判断条件：如果长宽比合理，且图像质量良好，优先使用简单缩放
            if 2.5 <= aspect_ratio <= 5.0:  # 扩大长宽比范围
                print(f"车牌长宽比{aspect_ratio:.2f}在合理范围内，进行详细检查...")

                # 检查图像是否已经足够方正
                gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray, 50, 150)
                lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=20, maxLineGap=15)

                if lines is not None and len(lines) > 0:
                    # 计算水平线和垂直线的数量
                    horizontal_lines = 0
                    vertical_lines = 0
                    total_lines = len(lines)

                    for line in lines:
                        x1, y1, x2, y2 = line[0]
                        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                        # 更宽松的角度判断
                        if abs(angle) < 20 or abs(angle - 180) < 20:  # 水平线
                            horizontal_lines += 1
                        elif abs(angle - 90) < 20 or abs(angle + 90) < 20:  # 垂直线
                            vertical_lines += 1

                    print(f"检测到 {total_lines} 条线，其中水平线: {horizontal_lines}, 垂直线: {vertical_lines}")

                    # 更宽松的判断条件：如果检测到足够的直线，说明车牌结构比较规整
                    if horizontal_lines >= 1 and vertical_lines >= 1 and total_lines >= 3:
                        print("检测到车牌结构比较规整，跳过透视矫正，保持原始比例缩放")
                        # 保持原始长宽比，只调整高度到目标值
                        target_width = int(target_height * aspect_ratio)
                        resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
                        enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
                        return enhanced
                    else:
                        print("直线检测结果不理想，尝试轮廓检测...")
                else:
                    print("未检测到足够的直线，尝试轮廓检测...")

            # 2. 如果确实需要矫正，进行轮廓检测和透视变换
            print("车牌需要矫正，开始轮廓检测...")

            # 灰度化
            gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
            print("灰度化完成")

            # 高斯模糊去噪
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            # 自适应阈值二值化
            binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 11, 2)

            # 形态学操作，连接断裂的轮廓
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

            # 边缘检测
            edges = cv2.Canny(binary, 50, 150)

            # 查找轮廓
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                print("未找到轮廓，使用简单缩放作为备选方案")
                target_width = int(target_height * 3.5)
                resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
                enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
                return enhanced

            print(f"找到 {len(contours)} 个轮廓")

            # 筛选符合车牌特征的轮廓
            plate_contours = []
            roi_area = h * w

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < max(500, roi_area * 0.05):  # 面积过滤
                    continue

                # 计算轮廓的边界矩形
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = cw / float(ch)

                # 车牌长宽比通常在2.5-4.5之间
                if 2.0 <= aspect_ratio <= 5.0:
                    plate_contours.append(contour)
                    print(f"找到候选车牌轮廓，面积: {area}, 长宽比: {aspect_ratio:.2f}")

            if not plate_contours:
                print("未找到符合车牌形状的轮廓，使用简单缩放作为备选方案")
                target_width = int(target_height * 3.5)
                resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
                enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
                return enhanced

            # 选择最大的候选轮廓
            best_contour = max(plate_contours, key=cv2.contourArea)
            print(f"选择最佳轮廓，面积: {cv2.contourArea(best_contour)}")

            # 多边形逼近，获取四个角点
            epsilon = 0.02 * cv2.arcLength(best_contour, True)
            approx = cv2.approxPolyDP(best_contour, epsilon, True)

            print(f"多边形逼近得到 {len(approx)} 个顶点")

            # 如果逼近的顶点不是4个，尝试调整epsilon
            if len(approx) != 4:
                print("尝试调整epsilon重新逼近...")
                for factor in [0.01, 0.03, 0.05, 0.1]:
                    epsilon = factor * cv2.arcLength(best_contour, True)
                    approx = cv2.approxPolyDP(best_contour, epsilon, True)
                    if len(approx) == 4:
                        print(f"调整epsilon={factor}后得到4个顶点")
                        break

            # 如果仍然不是4个顶点，使用最小外接矩形
            if len(approx) != 4:
                print("使用最小外接矩形作为备选方案")
                rect = cv2.minAreaRect(best_contour)
                box = cv2.boxPoints(rect)
                corners = _order_points(box)
            else:
                # 获取车牌四个角点坐标
                corners = _order_points(approx.reshape(4, 2))

            print(f"最终角点坐标: {corners}")

            # 检查角点是否构成一个合理的矩形
            def calculate_angle(p1, p2, p3):
                """计算三点构成的角度"""
                v1 = p1 - p2
                v2 = p3 - p2
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle) * 180 / np.pi
                return angle

            # 检查四个角的角度
            angles = []
            for i in range(4):
                p1 = corners[i]
                p2 = corners[(i + 1) % 4]
                p3 = corners[(i + 2) % 4]
                angle = calculate_angle(p1, p2, p3)
                angles.append(angle)

            print(f"四个角的角度: {[f'{a:.1f}°' for a in angles]}")

            # 更严格的判断：如果角度误差太大，或者轮廓检测结果不理想，使用简单缩放
            angle_errors = [abs(a - 90) for a in angles]
            max_angle_error = max(angle_errors)
            avg_angle_error = sum(angle_errors) / len(angle_errors)

            print(f"角度误差 - 最大: {max_angle_error:.1f}°, 平均: {avg_angle_error:.1f}°")

            # 更严格的条件：只有当角度误差很小且轮廓检测很准确时才进行透视变换
            if max_angle_error > 25 or avg_angle_error > 15:  # 更严格的角度要求
                print(f"角度误差过大(最大{max_angle_error:.1f}°, 平均{avg_angle_error:.1f}°)，使用简单缩放而非透视变换，保持原始比例")
                target_width = int(target_height * aspect_ratio)
                resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
                enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
                return enhanced

            # 额外检查：计算轮廓的矩形度，如果矩形度不够高，也不进行透视变换
            contour_area = cv2.contourArea(best_contour)
            x, y, w, h = cv2.boundingRect(best_contour)
            bounding_rect_area = w * h
            rectangularity = contour_area / bounding_rect_area if bounding_rect_area > 0 else 0

            print(f"轮廓矩形度: {rectangularity:.3f}")

            if rectangularity < 0.7:  # 如果矩形度不够高，说明轮廓不够规整
                print(f"轮廓矩形度过低({rectangularity:.3f})，使用简单缩放而非透视变换，保持原始比例")
                target_width = int(target_height * aspect_ratio)
                resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
                enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
                return enhanced

            # 计算目标尺寸（保持合理的车牌比例，但不超过标准范围）
            # 如果原始比例在合理范围内，保持原始比例；否则使用标准比例
            if 2.5 <= aspect_ratio <= 4.5:
                target_width = int(target_height * aspect_ratio)
                print(f"保持原始比例 {aspect_ratio:.2f}:1")
            else:
                target_width = int(target_height * 3.5)
                print(f"使用标准比例 3.5:1 (原始比例 {aspect_ratio:.2f}:1 超出合理范围)")

            # 目标矩形的四个角点
            dst_points = np.array([
                [0, 0],
                [target_width - 1, 0],
                [target_width - 1, target_height - 1],
                [0, target_height - 1]
            ], dtype="float32")

            print(f"源角点: {corners}")
            print(f"目标角点: {dst_points}")

            # 计算透视变换矩阵
            M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst_points)

            # 执行透视变换
            warped = cv2.warpPerspective(plate_roi, M, (target_width, target_height))

            # 检查变换结果
            if warped is not None and warped.shape[0] > 0 and warped.shape[1] > 0:
                # 轻微增强对比度
                enhanced = cv2.convertScaleAbs(warped, alpha=1.1, beta=5)
                print(f"增强车牌矫正完成，输出尺寸: {enhanced.shape}")
                return enhanced
            else:
                print("透视变换失败，使用简单缩放")
                target_width = int(target_height * 3.5)
                resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
                enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
                return enhanced

        except Exception as e:
            print(f"增强车牌矫正失败: {e}")
            # 异常时使用简单缩放作为备选方案
            target_width = int(target_height * 3.5)
            resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
            enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
            return enhanced

    def recognize_plate_with_box(self, image_path):
        """返回 (plate_img_path, plate_text, plate_box, plate_color)"""
        try:
            res = self.process_image(image_path)
            if not res:
                return None, "未识别到车牌", None, ""

            best = res[0]
            plate_box = best.get('box')
            plate_text = best.get('text', '')
            plate_type = best.get('plate_type', '')

            # 检查是否有有效的车牌框
            if plate_box is None:
                return None, plate_text, None, plate_type

            x1, y1, x2, y2 = plate_box
            print(f"检测到车牌框: ({x1}, {y1}, {x2}, {y2})")

            img = _imread_unicode(image_path)
            if img is None:
                return None, plate_text, plate_box, plate_type

            roi = img[y1:y2, x1:x2]
            print(f"提取的车牌图像尺寸: {roi.shape}")

            # 使用新的车牌矫正函数
            corrected_roi = rectify_plate_image(roi)
            if corrected_roi is not None:
                print(f"矫正后的图像尺寸: {corrected_roi.shape}")
                try:
                    tmp_path = write_temporary_image(corrected_roi, prefix="hyperlpr_plate_")
                    print(f"矫正成功，保存到: {tmp_path}")
                    return tmp_path, plate_text, plate_box, plate_type
                except OSError:
                    print("矫正图像保存失败，使用原始图像")
                    tmp_path = write_temporary_image(roi, prefix="hyperlpr_plate_")
                    return tmp_path, plate_text, plate_box, plate_type
            else:
                # 矫正失败，返回原始ROI
                print("矫正失败，使用原始图像")
                try:
                    tmp_path = write_temporary_image(roi, prefix="hyperlpr_plate_")
                    print(f"原始图像保存成功: {tmp_path}")
                    return tmp_path, plate_text, plate_box, plate_type
                except OSError:
                    print("原始图像保存也失败")
                    return None, plate_text, plate_box, plate_type

        except Exception as e:
            print(f"recognize_plate_with_box 错误: {e}")
            return None, "检测失败", None, ""

    def recognize_plate(self, image_path):
        """简化接口，返回 (plate_img_path, plate_text)"""
        p, t, _, _ = self.recognize_plate_with_box(image_path)
        return p, t

    # 已移除：绘制结果的演示函数


def _order_points(pts):
    """
    改进的角点排序函数，确保四个角点按照正确的顺序排列
    顺序：左上、右上、右下、左下
    """
    pts = np.array(pts, dtype="float32")

    # 方法1：使用质心计算更精确的排序
    # 计算质心
    centroid = np.mean(pts, axis=0)

    # 计算每个点到质心的角度
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])

    # 按照角度排序，确保顺序正确
    # 从左上角开始，顺时针排列
    sorted_indices = np.argsort(angles)

    # 重新排列角点
    ordered_pts = pts[sorted_indices]

    # 确保第一个点是左上角（x+y最小）
    sums = ordered_pts.sum(axis=1)
    top_left_idx = np.argmin(sums)

    # 重新排列，使左上角在第一位
    final_pts = np.roll(ordered_pts, -top_left_idx, axis=0)

    # 验证排序是否正确
    # 左上角：x+y最小
    # 右上角：y-x最小
    # 右下角：x+y最大
    # 左下角：x-y最小

    rect = np.zeros((4, 2), dtype="float32")

    # 更精确的排序逻辑
    sums = final_pts.sum(axis=1)
    diffs = final_pts[:, 1] - final_pts[:, 0]  # y-x
    neg_diffs = final_pts[:, 0] - final_pts[:, 1]  # x-y

    rect[0] = final_pts[np.argmin(sums)]      # 左上角：x+y最小
    rect[1] = final_pts[np.argmin(diffs)]     # 右上角：y-x最小
    rect[2] = final_pts[np.argmax(sums)]      # 右下角：x+y最大
    rect[3] = final_pts[np.argmin(neg_diffs)] # 左下角：x-y最小

    print(f"角点排序结果:")
    print(f"  左上角: ({rect[0][0]:.1f}, {rect[0][1]:.1f})")
    print(f"  右上角: ({rect[1][0]:.1f}, {rect[1][1]:.1f})")
    print(f"  右下角: ({rect[2][0]:.1f}, {rect[2][1]:.1f})")
    print(f"  左下角: ({rect[3][0]:.1f}, {rect[3][1]:.1f})")

    return rect


def _legacy_contour_based_plate_correction(bgr, target_height: int = 240):
    """改进的轮廓检测车牌矫正方法

    步骤：
    1. 多策略图像预处理(灰度化、二值化、降噪、边缘检测)
    2. 多尺度轮廓检测和筛选
    3. 多种角点检测方法(approxPolyDP + 最小外接矩形 + 霍夫直线)
    4. 透视变换和结果验证
    """
    try:
        print("开始改进的轮廓检测车牌矫正...")

        # 1. 图像预处理：灰度化、二值化、降噪（与第一个算法完全一致）
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        print(f"灰度化完成，尺寸: {gray.shape}")

        # 高斯模糊降噪（与第一个算法一致）
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 自适应阈值二值化
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 11, 2)

        # 形态学操作进一步降噪（与第一个算法一致）
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        print("图像预处理完成")

        # 2. 用OpenCV的findContours提取轮廓（与第一个算法一致）
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print("未找到轮廓")
            return None

        print(f"找到 {len(contours)} 个轮廓")

        # 3. 简化的轮廓筛选（与第一个算法保持一致）
        plate_contours = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 500:  # 过滤太小的轮廓（与第一个算法一致）
                continue

            # 计算轮廓的边界矩形
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h

            # 车牌的长宽比通常在2.0-5.0之间（与第一个算法一致）
            if 2.0 <= aspect_ratio <= 5.0:
                plate_contours.append(contour)
                print(f"找到候选车牌轮廓，面积: {area}, 长宽比: {aspect_ratio:.2f}")

        if not plate_contours:
            print("未找到符合车牌形状的轮廓")
            return None

        # 选择最大的候选轮廓
        best_contour = max(plate_contours, key=cv2.contourArea)
        print(f"选择最佳轮廓，面积: {cv2.contourArea(best_contour)}")

        # 4. 通过approxPolyDP对轮廓进行多边形逼近，得到近似的四个顶点（与第一个算法一致）
        epsilon = 0.02 * cv2.arcLength(best_contour, True)
        approx = cv2.approxPolyDP(best_contour, epsilon, True)

        print(f"多边形逼近得到 {len(approx)} 个顶点")

        # 如果逼近的顶点不是4个，尝试调整epsilon
        if len(approx) != 4:
            print("尝试调整epsilon重新逼近...")
            for factor in [0.01, 0.03, 0.05, 0.1]:
                epsilon = factor * cv2.arcLength(best_contour, True)
                approx = cv2.approxPolyDP(best_contour, epsilon, True)
                if len(approx) == 4:
                    print(f"调整epsilon={factor}后得到4个顶点")
                    break

        # 如果仍然不是4个顶点，使用最小外接矩形
        if len(approx) != 4:
            print("使用最小外接矩形作为备选方案")
            rect = cv2.minAreaRect(best_contour)
            box = cv2.boxPoints(rect)
            corners = _order_points(box)
        else:
            # 5. 获取车牌四个角点坐标
            corners = _order_points(approx.reshape(4, 2))

        print(f"最终角点坐标: {corners}")

        # 5. 透视变换
        target_width = int(target_height * 3.5)
        dst_points = np.array([
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1]
        ], dtype="float32")

        # 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst_points)

        # 执行透视变换
        warped = cv2.warpPerspective(bgr, M, (target_width, target_height))

        # 6. 检查变换结果（简化验证）
        if warped is not None and warped.shape[0] > 0 and warped.shape[1] > 0:
            # 轻微增强
            enhanced = cv2.convertScaleAbs(warped, alpha=1.1, beta=5)
            print(f"透视矫正完成，输出尺寸: {enhanced.shape}")
            return enhanced
        else:
            print("透视变换失败")
            return None

    except Exception as e:
        print(f"透视矫正失败: {e}")
        return None




def simple_rectify_plate(bgr, target_height: int = 240):
    """简化的车牌矫正方案：基于最小外接矩形
    使用更保守的参数，确保稳定性
    """
    try:
        print("使用简化矫正方案")

        # 转换为灰度图
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # 高斯模糊去噪
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        # 自适应阈值二值化
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 11, 2)

        # 形态学操作
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # 边缘检测
        edges = cv2.Canny(binary, 30, 100)

        # 查找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print("未找到轮廓，返回原始图像")
            return bgr

        # 找到最大的轮廓
        largest_contour = max(contours, key=cv2.contourArea)

        # 计算最小外接矩形
        rect = cv2.minAreaRect(largest_contour)
        box = cv2.boxPoints(rect)
        box = _order_points(box)

        print(f"检测到的矩形角点: {box}")

        # 计算目标尺寸 - 使用更保守的比例
        target_width = int(target_height * 3.2)  # 稍微保守一点的比例

        # 目标矩形
        dst_points = np.array([
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1]
        ], dtype="float32")

        print(f"目标尺寸: {target_width}x{target_height}")

        # 透视变换
        M = cv2.getPerspectiveTransform(box.astype(np.float32), dst_points)
        warped = cv2.warpPerspective(bgr, M, (target_width, target_height))

        print(f"矫正后图像尺寸: {warped.shape}")

        # 轻微的图像增强
        enhanced = cv2.convertScaleAbs(warped, alpha=1.05, beta=2)

        return enhanced

    except Exception as e:
        print(f"简化矫正失败: {e}")
        return bgr


def contour_based_plate_correction(bgr, target_height: int = 240):
    """基于轮廓检测的车牌矫正"""
    try:
        print("开始基于轮廓的车牌矫正...")

        # 1. 图像预处理：灰度化、二值化、降噪
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        print(f"灰度化完成，尺寸: {gray.shape}")

        # 高斯模糊去噪
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 自适应阈值二值化
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 11, 2)

        # 形态学操作：闭运算连接断裂的轮廓
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # 2. 查找轮廓
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print(f"找到 {len(contours)} 个轮廓")

        if not contours:
            print("未找到轮廓")
            return None

        # 3. 筛选可能的车牌轮廓
        plate_contours = []
        for contour in contours:
            # 计算轮廓面积
            area = cv2.contourArea(contour)
            if area < 1000:  # 面积太小，跳过
                continue

            # 计算轮廓的边界矩形
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h

            # 车牌通常宽高比在2.5-5之间
            if 2.0 <= aspect_ratio <= 6.0:
                plate_contours.append((contour, area, aspect_ratio))
                print(f"候选轮廓: 面积={area:.0f}, 宽高比={aspect_ratio:.2f}")

        if not plate_contours:
            print("未找到符合车牌特征的轮廓")
            return None

        # 4. 选择最佳轮廓（面积最大且宽高比合理）
        plate_contours.sort(key=lambda x: x[1], reverse=True)  # 按面积排序
        best_contour = plate_contours[0][0]
        print(f"选择最佳轮廓，面积: {plate_contours[0][1]:.0f}")

        # 5. 多边形逼近
        epsilon = 0.02 * cv2.arcLength(best_contour, True)
        approx = cv2.approxPolyDP(best_contour, epsilon, True)

        print(f"多边形逼近得到 {len(approx)} 个顶点")

        # 如果逼近的顶点不是4个，尝试调整epsilon
        if len(approx) != 4:
            print("尝试调整epsilon重新逼近...")
            for factor in [0.01, 0.03, 0.05, 0.1]:
                epsilon = factor * cv2.arcLength(best_contour, True)
                approx = cv2.approxPolyDP(best_contour, epsilon, True)
                if len(approx) == 4:
                    print(f"调整epsilon={factor}后得到4个顶点")
                    break

        # 如果仍然不是4个顶点，使用最小外接矩形
        if len(approx) != 4:
            print("使用最小外接矩形作为备选方案")
            rect = cv2.minAreaRect(best_contour)
            box = cv2.boxPoints(rect)
            corners = _order_points(box)
        else:
            # 5. 获取车牌四个角点坐标
            corners = _order_points(approx.reshape(4, 2))

        print(f"最终角点坐标: {corners}")

        # 计算目标尺寸（车牌标准比例 3.5:1）
        target_width = int(target_height * 3.5)

        # 目标矩形的四个角点
        dst_points = np.array([
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1]
        ], dtype="float32")

        # 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst_points)

        # 执行透视变换
        warped = cv2.warpPerspective(bgr, M, (target_width, target_height))

        # 检查变换结果
        if warped is not None and warped.shape[0] > 0 and warped.shape[1] > 0:
            # 轻微增强
            enhanced = cv2.convertScaleAbs(warped, alpha=1.1, beta=5)
            print(f"透视矫正完成，输出尺寸: {enhanced.shape}")
            return enhanced
        else:
            print("透视变换失败")
            return None

    except Exception as e:
        print(f"透视矫正失败: {e}")
        return None


def resize_plate_image(bgr, target_height: int = 240):
    """最简单的车牌图像处理：直接调整到标准尺寸（最后备用方案）"""
    try:
        if bgr is None or bgr.size == 0:
            return bgr

        h, w = bgr.shape[:2]
        print(f"最后备用缩放方案，原始尺寸: {w}x{h}")

        # 计算目标宽度（保持车牌比例）
        target_width = int(target_height * 3.5)

        # 缩放图像
        resized = cv2.resize(bgr, (target_width, target_height), interpolation=cv2.INTER_CUBIC)

        # 轻微增强
        enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)

        print(f"最后备用缩放完成，输出尺寸: {enhanced.shape}")
        return enhanced

    except Exception as e:
        print(f"最后备用缩放失败: {e}")
        return bgr


def rectify_plate_image(bgr, target_height: int = 240):
    """简化的车牌透视矫正：将倾斜的车牌矫正为正面视角

    使用与第一个算法相同的简单策略
    """
    try:
        if bgr is None or bgr.size == 0:
            return bgr

        print(f"开始车牌矫正，原始尺寸: {bgr.shape}")

        # 如果图像太小，先放大
        h, w = bgr.shape[:2]
        if h < 60 or w < 150:
            scale_factor = max(240 / h, 600 / w)
            new_w = int(w * scale_factor)
            new_h = int(h * scale_factor)
            bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            print(f"放大后尺寸: {new_w}x{new_h}")

        # 使用基于轮廓检测的透视矫正算法
        corrected = contour_based_plate_correction(bgr, target_height)

        if corrected is not None:
            print("透视矫正成功")
            return corrected
        else:
            print("透视矫正失败，使用备用方案")
            return resize_plate_image(bgr, target_height)

    except Exception as e:
        print(f"透视矫正失败: {e}")
        return resize_plate_image(bgr, target_height)


# 模块级别的函数，供主程序调用
_detector_instance = None

def get_detector():
    """获取检测器实例（单例模式）"""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = LicensePlateDetector()
    return _detector_instance

def recognize_plate_with_box(image_path):
    """模块级别的函数，返回 (plate_img_path, plate_text, plate_box, plate_color)"""
    try:
        detector = get_detector()
        return detector.recognize_plate_with_box(image_path)
    except ImportError as e:
        if "hyperlpr3" in str(e):
            print(f"模块级别 recognize_plate_with_box 错误: {e}")
            print("请确保 hyperlpr3 已安装，或等待自动安装完成")
            return None, "hyperlpr3模块未安装", None, ""
        else:
            print(f"模块级别 recognize_plate_with_box 错误: {e}")
            return None, "检测失败", None, ""
    except Exception as e:
        print(f"模块级别 recognize_plate_with_box 错误: {e}")
        return None, "检测失败", None, ""

def recognize_plate(image_path):
    """模块级别的函数，返回 (plate_img_path, plate_text)"""
    detector = get_detector()
    return detector.recognize_plate(image_path)
