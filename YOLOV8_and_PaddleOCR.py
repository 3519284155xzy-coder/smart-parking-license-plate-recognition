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
import tempfile
from ultralytics import YOLO
import builtins as _builtins  # 控制台输出控制

# ========== 控制台输出：默认静默，仅在需要时开启 ==========
VERBOSE = False

def set_verbose(enabled: bool) -> None:
    """设置算法模块的控制台输出是否详细。默认关闭。"""
    global VERBOSE, print
    VERBOSE = bool(enabled)
    print = _builtins.print if VERBOSE else (lambda *args, **kwargs: None)

# 默认静默
print = (lambda *args, **kwargs: None)
from paddleocr import PaddleOCR
import importlib
import sys

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

class LicensePlatePaddleOCR:
    def __init__(self):
        print("正在初始化车牌定位模型和PaddleOCR...")

        # 初始化车牌定位模型
        try:
            self.plate_model = YOLO('model/LP_Localization.pt')
            print("车牌定位模型加载成功")
        except Exception as e:
            print(f"车牌定位模型加载失败: {e}")
            self.plate_model = None
        # 不使用车辆检测模型，保持整帧车牌定位 → OCR 的简洁流程
        self.vehicle_model = None
        self.mycar_model = None

        # 初始化PaddleOCR
        try:
            # 尝试不同的PaddleOCR初始化方式
            try:
                # 新版本PaddleOCR可能不支持show_log参数
                self.ocr = PaddleOCR(use_angle_cls=True, lang='ch')
            except Exception as e1:
                print(f"第一次初始化失败: {e1}")
                try:
                    # 尝试最基本的初始化
                    self.ocr = PaddleOCR(lang='ch')
                except Exception as e2:
                    print(f"第二次初始化失败: {e2}")
                    try:
                        # 最后尝试不带任何参数
                        self.ocr = PaddleOCR()
                    except Exception as e3:
                        print(f"第三次初始化失败: {e3}")
                        raise e3
            print("PaddleOCR模型加载成功")
        except Exception as e:
            print(f"PaddleOCR模型加载失败: {e}")
            print("将使用备用字符识别方法")
            self.ocr = None

        print("模型初始化完成")

    def detect_license_plates(self, image):
        """直接使用车牌定位模型检测车牌"""
        if self.plate_model is None:
            print("车牌定位模型未加载")
            return []

        try:
            print(f"开始检测车牌，图像尺寸: {image.shape}")

            # 直接在整帧上使用车牌模型（对齐第三算法的无车辆先验思路）
            results = self.plate_model(image)

            license_plates = []

            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    print(f"检测到 {len(boxes)} 个候选框")
                    for i, box in enumerate(boxes):
                        # 获取边界框坐标和置信度
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())

                        print(f"候选框 {i+1}: 坐标=({int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}), 置信度={confidence:.3f}, 类别={class_id}")

                        # 更严格的过滤，参照第三算法思想
                        if confidence > 0.30:
                            img_h, img_w = image.shape[:2]
                            bw, bh = int(x2 - x1), int(y2 - y1)
                            if bw <= 0 or bh <= 0:
                                continue
                            aspect = bw / float(bh)
                            if not (2.0 <= aspect <= 6.5):
                                continue
                            if bw < int(img_w * 0.08) or bh < int(img_h * 0.04):
                                continue
                            license_plates.append((int(x1), int(y1), int(x2), int(y2), float(confidence)))
                            print(f"✓ 检测到车牌: ({int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}), 置信度: {confidence:.3f}")
                        else:
                            print(f"✗ 置信度过低，跳过: {confidence:.3f}")
                else:
                    print("未检测到任何候选框")

            print(f"最终检测到 {len(license_plates)} 个车牌")
            return license_plates

        except Exception as e:
            print(f"车牌检测失败: {e}")
            import traceback
            traceback.print_exc()
            return []

    def recognize_plate_text(self, plate_image):
        """使用PaddleOCR识别车牌文字"""
        if self.ocr is None:
            print("PaddleOCR模型未加载，尝试使用备用方法")
            # 使用简单的字符识别方法作为备用
            return self._simple_character_recognition(plate_image)

        try:
            # 使用PaddleOCR进行文字识别
            results = self.ocr.ocr(plate_image, cls=True)

            if results and results[0]:
                # 提取识别结果
                text_results = []
                for line in results[0]:
                    if line and len(line) >= 2:
                        text = line[1][0]  # 提取文字
                        confidence = line[1][1]  # 提取置信度
                        if confidence > 0.5:  # 只保留置信度大于0.5的结果
                            text_results.append(text)

                # 合并所有识别出的文字
                plate_text = ''.join(text_results)

                # 过滤掉不需要的字符
                plate_text = self._clean_plate_text(plate_text)

                print(f"识别结果: {plate_text}")
                return plate_text
            else:
                print("未识别到文字")
                return ""

        except Exception as e:
            print(f"文字识别失败: {e}")
            return ""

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

    def _simple_character_recognition(self, plate_image):
        """简单的字符识别方法（备用）"""
        try:
            print("使用简单字符识别方法")

            # 图像预处理
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)

            # 增强对比度
            enhanced = cv2.convertScaleAbs(gray, alpha=1.5, beta=10)

            # 二值化
            _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # 形态学操作
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

            # 查找轮廓
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # 简单的字符识别逻辑（基于轮廓分析）
            if len(contours) >= 5:  # 车牌通常有7-8个字符
                # 基于轮廓数量和位置进行简单判断
                print(f"检测到 {len(contours)} 个字符轮廓")
                return "车牌字符检测成功"  # 改为更明确的描述
            else:
                print(f"只检测到 {len(contours)} 个轮廓，可能不是有效车牌")
                return "未识别到有效字符"

        except Exception as e:
            print(f"简单字符识别失败: {e}")
            return "识别失败"

    def _backup_detection(self, image):
        """备用检测方法，使用传统计算机视觉方法"""
        try:
            print("使用备用检测方法...")

            # 转换为灰度图
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # 高斯模糊
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            # 边缘检测
            edges = cv2.Canny(blurred, 50, 150)

            # 形态学操作
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

            # 查找轮廓
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            license_plates = []

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 1000:  # 过滤小面积轮廓
                    continue

                # 计算轮廓的边界矩形
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h

                # 车牌的长宽比通常在2.5-5.0之间
                if 2.5 <= aspect_ratio <= 5.0:
                    # 计算置信度（基于面积和长宽比）
                    confidence = min(0.8, area / 10000.0)
                    license_plates.append((x, y, x + w, y + h, confidence))
                    print(f"备用方法检测到车牌: ({x}, {y}, {x + w}, {y + h}), 置信度: {confidence:.3f}")

            # 按置信度排序，返回置信度最高的
            license_plates.sort(key=lambda x: x[4], reverse=True)
            print(f"备用方法检测到 {len(license_plates)} 个候选车牌")

            return license_plates[:1]  # 只返回置信度最高的一个

        except Exception as e:
            print(f"备用检测方法失败: {e}")
            return []

    def _order_points(self, pts):
        """对四个角点进行排序：左上、右上、右下、左下"""
        rect = np.zeros((4, 2), dtype="float32")

        # 计算四个角点的和与差
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)

        # 左上角：和最小
        rect[0] = pts[np.argmin(s)]
        # 右下角：和最大
        rect[2] = pts[np.argmax(s)]
        # 右上角：差最小
        rect[1] = pts[np.argmin(diff)]
        # 左下角：差最大
        rect[3] = pts[np.argmax(diff)]

        return rect


    def enhanced_plate_rectification(self, plate_roi, target_height=240):
        """优化的车牌矫正函数 - 多策略组合"""
        try:
            if plate_roi is None or plate_roi.size == 0:
                print("输入图像为空")
                return None

            h, w = plate_roi.shape[:2]
            print(f"输入图像尺寸: {w}x{h}")

            # 如果图像太小，先放大
            if h < 60 or w < 150:
                scale_factor = max(240 / h, 600 / w)
                new_w = int(w * scale_factor)
                new_h = int(h * scale_factor)
                plate_roi = cv2.resize(plate_roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                h, w = new_h, new_w
                print(f"放大后尺寸: {w}x{h}")

            # 尝试多种矫正策略，优先使用更有效的方法
            strategies = [
                self._strategy_rotation_correction,          # 新增：旋转矫正
                self._strategy_advanced_line_correction,     # 高级直线检测矫正
                self._strategy_enhanced_contour_correction,  # 增强轮廓矫正
                self._strategy_color_guided_correction,
                self._strategy_edge_based_correction,
                self._strategy_contour_based_correction,
                self._strategy_hough_line_correction
            ]

            best_result = None
            best_score = 0

            for i, strategy in enumerate(strategies):
                try:
                    print(f"尝试策略 {i+1}: {strategy.__name__}")
                    result = strategy(plate_roi, target_height)
                    if result is not None:
                        score = self._assess_rectification_quality(result)
                        print(f"策略 {i+1} 质量评分: {score:.3f}")
                        if score > best_score:
                            best_score = score
                            best_result = result
                            print(f"策略 {i+1} 成为当前最佳")
                except Exception as e:
                    print(f"策略 {i+1} 失败: {e}")
                    continue

            if best_result is not None:
                print(f"最佳矫正结果，质量评分: {best_score:.3f}")
                return best_result
            else:
                print("所有策略都失败，使用简单缩放")
                return self._simple_resize_correction(plate_roi, target_height)

        except Exception as e:
            print(f"车牌矫正失败: {e}")
            return self._simple_resize_correction(plate_roi, target_height)

    def _strategy_rotation_correction(self, plate_roi, target_height):
        """策略0: 旋转矫正 - 基于直线检测的简单有效方法"""
        try:
            print("使用旋转矫正策略")

            # 1. 预处理
            gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)

            # 增强对比度
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

            # 2. 边缘检测
            edges = cv2.Canny(enhanced, 50, 150)

            # 3. 霍夫直线检测
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=50)

            if lines is None or len(lines) == 0:
                print("旋转矫正未检测到直线")
                return None

            print(f"检测到 {len(lines)} 条直线")

            # 4. 分析直线角度
            angles = []
            for line in lines:
                rho, theta = line[0]
                angle = theta * 180 / np.pi
                # 将角度标准化到 [-90, 90] 范围
                if angle > 90:
                    angle -= 180
                elif angle < -90:
                    angle += 180
                angles.append(angle)

            # 5. 找到最可能的角度（使用众数）
            angle_counts = {}
            for angle in angles:
                # 将角度四舍五入到最近的整数
                rounded_angle = round(angle)
                angle_counts[rounded_angle] = angle_counts.get(rounded_angle, 0) + 1

            # 找到出现次数最多的角度
            most_common_angle = max(angle_counts, key=angle_counts.get)
            angle_count = angle_counts[most_common_angle]

            print(f"最可能的角度: {most_common_angle}° (出现 {angle_count} 次)")

            # 6. 如果角度接近0度，说明车牌已经比较正了
            if abs(most_common_angle) < 5:
                print("车牌已经比较正，无需旋转")
                return self._simple_resize_correction(plate_roi, target_height)

            # 7. 应用旋转矫正
            h, w = plate_roi.shape[:2]
            center = (w // 2, h // 2)

            # 创建旋转矩阵
            rotation_matrix = cv2.getRotationMatrix2D(center, -most_common_angle, 1.0)

            # 计算旋转后的图像尺寸
            cos_angle = abs(rotation_matrix[0, 0])
            sin_angle = abs(rotation_matrix[0, 1])
            new_w = int((h * sin_angle) + (w * cos_angle))
            new_h = int((h * cos_angle) + (w * sin_angle))

            # 调整旋转矩阵的平移部分
            rotation_matrix[0, 2] += (new_w - w) / 2
            rotation_matrix[1, 2] += (new_h - h) / 2

            # 应用旋转
            rotated = cv2.warpAffine(plate_roi, rotation_matrix, (new_w, new_h),
                                   flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)

            print(f"旋转角度: {-most_common_angle}°, 新尺寸: {new_w}x{new_h}")

            # 8. 裁剪到合适的尺寸
            result = self._crop_to_plate_region(rotated, target_height)

            if result is not None:
                print(f"旋转矫正成功，质量评分: {self._assess_rectification_quality(result):.3f}")

            return result

        except Exception as e:
            print(f"旋转矫正失败: {e}")
            return None

    def _crop_to_plate_region(self, image, target_height):
        """裁剪到车牌区域"""
        try:
            h, w = image.shape[:2]

            # 计算目标宽度（车牌长宽比约为3.5:1）
            target_width = int(target_height * 3.5)

            # 如果图像太小，直接调整大小
            if w < target_width or h < target_height:
                return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_CUBIC)

            # 计算裁剪区域（居中）
            start_x = (w - target_width) // 2
            start_y = (h - target_height) // 2

            # 确保裁剪区域在图像范围内
            start_x = max(0, start_x)
            start_y = max(0, start_y)
            end_x = min(w, start_x + target_width)
            end_y = min(h, start_y + target_height)

            # 裁剪图像
            cropped = image[start_y:end_y, start_x:end_x]

            # 调整到目标尺寸
            result = cv2.resize(cropped, (target_width, target_height), interpolation=cv2.INTER_CUBIC)

            return result

        except Exception as e:
            print(f"裁剪到车牌区域失败: {e}")
            return None

    def _strategy_advanced_line_correction(self, plate_roi, target_height):
        """策略0: 高级直线检测矫正 - 专门针对倾斜车牌"""
        try:
            print("使用高级直线检测矫正策略")

            # 1. 多种预处理
            gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)

            # 增强对比度
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

            # 2. 多种边缘检测方法
            edge_methods = [
                ("CANNY_STANDARD", lambda img: cv2.Canny(img, 50, 150)),
                ("CANNY_ENHANCED", lambda img: cv2.Canny(enhanced, 30, 100)),
                ("SOBEL", lambda img: cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_64F, 1, 1, ksize=3))),
                ("LAPLACIAN", lambda img: cv2.convertScaleAbs(cv2.Laplacian(img, cv2.CV_64F))),
            ]

            best_corners = None
            best_score = 0

            for method_name, method_func in edge_methods:
                try:
                    edges = method_func(gray if "ENHANCED" not in method_name else enhanced)

                    # 形态学操作连接断裂的线条
                    kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
                    kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))

                    # 水平线条
                    horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel_horizontal)
                    # 垂直线条
                    vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel_vertical)

                    # 组合线条
                    combined_lines = cv2.bitwise_or(horizontal_lines, vertical_lines)

                    # 霍夫直线检测
                    lines = cv2.HoughLinesP(combined_lines, 1, np.pi/180, threshold=30,
                                          minLineLength=30, maxLineGap=10)

                    if lines is None or len(lines) == 0:
                        continue

                    print(f"{method_name} 检测到 {len(lines)} 条直线")

                    # 分析直线，寻找车牌边界
                    corners = self._find_plate_corners_from_lines(lines, plate_roi.shape)

                    if corners is not None:
                        # 评估角点质量
                        score = self._evaluate_corner_quality(corners, plate_roi.shape)
                        print(f"{method_name} 角点质量评分: {score:.3f}")

                        if score > best_score:
                            best_score = score
                            best_corners = corners
                            print(f"{method_name} 成为当前最佳")

                except Exception as e:
                    print(f"{method_name} 方法失败: {e}")
                    continue

            if best_corners is None:
                print("高级直线检测矫正未找到合适角点")
                return None

            # 3. 应用透视变换
            result = self._apply_perspective_transform(plate_roi, best_corners, target_height)

            if result is not None:
                print(f"高级直线检测矫正成功，质量评分: {self._assess_rectification_quality(result):.3f}")

            return result

        except Exception as e:
            print(f"高级直线检测矫正失败: {e}")
            return None

    def _find_plate_corners_from_lines(self, lines, img_shape):
        """从直线中寻找车牌角点"""
        try:
            h, w = img_shape[:2]

            # 分类直线：水平线和垂直线
            horizontal_lines = []
            vertical_lines = []

            for line in lines:
                x1, y1, x2, y2 = line[0]

                # 计算直线角度
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                angle = abs(angle)

                # 分类直线
                if angle < 30 or angle > 150:  # 水平线
                    horizontal_lines.append(line[0])
                elif 60 < angle < 120:  # 垂直线
                    vertical_lines.append(line[0])

            print(f"水平线: {len(horizontal_lines)}, 垂直线: {len(vertical_lines)}")

            if len(horizontal_lines) < 2 or len(vertical_lines) < 2:
                return None

            # 寻找最长的水平线和垂直线
            def get_line_length(line):
                x1, y1, x2, y2 = line
                return np.sqrt((x2-x1)**2 + (y2-y1)**2)

            # 选择最长的水平线
            horizontal_lines.sort(key=get_line_length, reverse=True)
            top_line = horizontal_lines[0]
            bottom_line = horizontal_lines[1] if len(horizontal_lines) > 1 else horizontal_lines[0]

            # 选择最长的垂直线
            vertical_lines.sort(key=get_line_length, reverse=True)
            left_line = vertical_lines[0]
            right_line = vertical_lines[1] if len(vertical_lines) > 1 else vertical_lines[0]

            # 计算交点
            corners = []

            # 计算四个交点
            for h_line in [top_line, bottom_line]:
                for v_line in [left_line, right_line]:
                    intersection = self._line_intersection(h_line, v_line)
                    if intersection is not None:
                        corners.append(intersection)

            if len(corners) < 4:
                print(f"交点不足: {len(corners)}")
                return None

            # 如果交点超过4个，选择最合理的4个
            if len(corners) > 4:
                corners = self._select_best_corners(corners, img_shape)

            if len(corners) != 4:
                return None

            # 排序角点：左上、右上、右下、左下
            corners = self._order_points(np.array(corners))

            return corners

        except Exception as e:
            print(f"从直线寻找角点失败: {e}")
            return None

    def _line_intersection(self, line1, line2):
        """计算两条直线的交点"""
        try:
            x1, y1, x2, y2 = line1
            x3, y3, x4, y4 = line2

            # 计算交点
            denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(denom) < 1e-10:  # 平行线
                return None

            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom

            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)

            return (x, y)

        except Exception as e:
            print(f"直线交点计算失败: {e}")
            return None

    def _select_best_corners(self, corners, img_shape):
        """从多个角点中选择最佳的4个"""
        try:
            h, w = img_shape[:2]

            # 计算每个角点到图像中心的距离
            center_x, center_y = w/2, h/2
            distances = [np.sqrt((x - center_x)**2 + (y - center_y)**2) for x, y in corners]

            # 选择距离中心最近的4个角点
            sorted_indices = np.argsort(distances)
            return [corners[i] for i in sorted_indices[:4]]

        except Exception as e:
            print(f"选择最佳角点失败: {e}")
            return corners[:4] if len(corners) >= 4 else corners

    def _evaluate_corner_quality(self, corners, img_shape):
        """评估角点质量"""
        try:
            if len(corners) != 4:
                return 0

            h, w = img_shape[:2]

            # 计算四边形的面积
            area = cv2.contourArea(corners.astype(np.float32))
            total_area = h * w

            # 面积分数
            area_score = min(1.0, area / (total_area * 0.1))

            # 长宽比分数
            x_coords = [p[0] for p in corners]
            y_coords = [p[1] for p in corners]
            width = max(x_coords) - min(x_coords)
            height = max(y_coords) - min(y_coords)

            if height == 0:
                return 0

            aspect_ratio = width / height
            aspect_score = 1.0 - abs(aspect_ratio - 3.5) / 3.5
            aspect_score = max(0.0, aspect_score)

            # 位置分数（越靠近中心越好）
            center_x = sum(x_coords) / 4
            center_y = sum(y_coords) / 4
            img_center_x, img_center_y = w/2, h/2
            distance = np.sqrt((center_x - img_center_x)**2 + (center_y - img_center_y)**2)
            max_distance = np.sqrt((w/2)**2 + (h/2)**2)
            position_score = 1.0 - distance / max_distance

            # 综合评分
            total_score = area_score * 0.4 + aspect_score * 0.4 + position_score * 0.2

            return total_score

        except Exception as e:
            print(f"角点质量评估失败: {e}")
            return 0

    def _strategy_enhanced_contour_correction(self, plate_roi, target_height):
        """策略0: 增强轮廓矫正 - 专门针对绿色车牌优化"""
        try:
            print("使用增强轮廓矫正策略")

            # 1. 多种预处理方法
            gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)

            # 增强对比度
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

            # 2. 多种二值化方法组合
            methods = [
                ("OTSU", lambda img: cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
                ("ADAPTIVE_GAUSSIAN", lambda img: cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)),
                ("ADAPTIVE_MEAN", lambda img: cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)),
                ("ENHANCED_OTSU", lambda img: cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
            ]

            best_contour = None
            best_score = 0

            for method_name, method_func in methods:
                try:
                    binary = method_func(gray if "ENHANCED" not in method_name else enhanced)

                    # 形态学操作 - 更精细的处理
                    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                    kernel_medium = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

                    # 先开运算去除噪声
                    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)
                    # 再闭运算连接断裂
                    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_medium)
                    # 最后膨胀确保轮廓完整
                    binary = cv2.morphologyEx(binary, cv2.MORPH_DILATE, kernel_small, iterations=1)

                    # 查找轮廓
                    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    h, w = plate_roi.shape[:2]
                    min_area = max(100, (h * w) * 0.05)  # 动态最小面积
                    max_area = (h * w) * 0.9  # 最大面积

                    for contour in contours:
                        area = cv2.contourArea(contour)
                        if area < min_area or area > max_area:
                            continue

                        # 计算轮廓的边界矩形
                        x, y, w_rect, h_rect = cv2.boundingRect(contour)
                        aspect_ratio = w_rect / h_rect

                        # 更宽松的长宽比条件
                        if 1.5 <= aspect_ratio <= 8.0:
                            # 计算轮廓质量分数
                            # 面积分数 + 长宽比分数 + 位置分数
                            area_score = min(1.0, area / (h * w * 0.3))
                            aspect_score = 1.0 - abs(aspect_ratio - 3.5) / 3.5
                            aspect_score = max(0.0, aspect_score)

                            # 位置分数：越靠近中心越好
                            center_x, center_y = x + w_rect/2, y + h_rect/2
                            img_center_x, img_center_y = w/2, h/2
                            distance = np.sqrt((center_x - img_center_x)**2 + (center_y - img_center_y)**2)
                            max_distance = np.sqrt((w/2)**2 + (h/2)**2)
                            position_score = 1.0 - distance / max_distance

                            total_score = area_score * 0.4 + aspect_score * 0.4 + position_score * 0.2

                            if total_score > best_score:
                                best_score = total_score
                                best_contour = contour
                                print(f"{method_name} 找到更好轮廓，分数: {total_score:.3f} (面积:{area_score:.2f}, 长宽比:{aspect_score:.2f}, 位置:{position_score:.2f})")

                except Exception as e:
                    print(f"{method_name} 方法失败: {e}")
                    continue

            if best_contour is None:
                print("增强轮廓矫正未找到合适轮廓")
                return None

            # 3. 更精确的角点检测
            corners = self._get_enhanced_corners_from_contour(best_contour)
            if corners is None:
                print("增强轮廓矫正角点检测失败")
                return None

            # 4. 应用透视变换
            result = self._apply_perspective_transform(plate_roi, corners, target_height)

            if result is not None:
                print(f"增强轮廓矫正成功，质量评分: {self._assess_rectification_quality(result):.3f}")

            return result

        except Exception as e:
            print(f"增强轮廓矫正失败: {e}")
            return None

    def _get_enhanced_corners_from_contour(self, contour):
        """增强的角点检测"""
        try:
            # 多种epsilon值尝试
            epsilon_factors = [0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2]

            for factor in epsilon_factors:
                epsilon = factor * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)

                if len(approx) == 4:
                    corners = self._order_points(approx.reshape(4, 2))
                    # 验证角点的合理性
                    if self._validate_corners(corners):
                        print(f"找到有效4角点，epsilon因子: {factor}")
                        return corners
                elif len(approx) > 4:
                    # 如果顶点太多，继续尝试更小的epsilon
                    continue
                elif len(approx) < 4:
                    # 如果顶点太少，尝试更大的epsilon
                    continue

            # 如果多边形逼近失败，使用最小外接矩形
            print("多边形逼近失败，使用最小外接矩形")
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            corners = self._order_points(box)

            if self._validate_corners(corners):
                return corners
            else:
                return None

        except Exception as e:
            print(f"增强角点检测失败: {e}")
            return None

    def _validate_corners(self, corners):
        """验证角点的合理性"""
        try:
            if corners is None or len(corners) != 4:
                return False

            # 检查角点是否形成合理的四边形
            # 计算四边形的面积
            area = cv2.contourArea(corners.astype(np.float32))
            if area < 100:  # 面积太小
                return False

            # 检查是否有重复的角点
            for i in range(4):
                for j in range(i+1, 4):
                    dist = np.linalg.norm(corners[i] - corners[j])
                    if dist < 10:  # 角点太近
                        return False

            # 检查是否形成凸四边形
            hull = cv2.convexHull(corners.astype(np.float32))
            if len(hull) != 4:
                return False

            return True

        except Exception as e:
            print(f"角点验证失败: {e}")
            return False

    def _strategy_color_guided_correction(self, plate_roi, target_height):
        """策略1: 基于颜色引导的矫正 - 优化绿色车牌检测"""
        try:
            # 转换到HSV颜色空间
            hsv = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2HSV)

            # 创建更精确的蓝色和绿色掩膜
            # 蓝色掩膜 - 更宽的范围
            blue_mask1 = cv2.inRange(hsv, (100, 50, 50), (130, 255, 255))
            blue_mask2 = cv2.inRange(hsv, (90, 40, 40), (140, 255, 255))
            blue_mask = cv2.bitwise_or(blue_mask1, blue_mask2)

            # 绿色掩膜 - 针对新能源车牌优化
            green_mask1 = cv2.inRange(hsv, (40, 50, 50), (80, 255, 255))
            green_mask2 = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
            green_mask = cv2.bitwise_or(green_mask1, green_mask2)

            # 计算掩膜质量
            blue_area = np.sum(blue_mask) // 255
            green_area = np.sum(green_mask) // 255

            print(f"蓝色区域: {blue_area}, 绿色区域: {green_area}")

            # 选择质量更好的掩膜
            if green_area > blue_area and green_area > 100:
                mask = green_mask
                print("使用绿色掩膜")
            elif blue_area > 100:
                mask = blue_mask
                print("使用蓝色掩膜")
            else:
                # 如果两种颜色都不够，尝试组合
                mask = cv2.bitwise_or(blue_mask, green_mask)
                print("使用组合掩膜")

            # 更精细的形态学操作
            kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            kernel_medium = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

            # 先开运算去除小噪声
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
            # 再闭运算连接断裂
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_medium, iterations=2)
            # 最后膨胀确保轮廓完整
            mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel_small, iterations=1)

            # 查找轮廓
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                print("颜色引导矫正未找到轮廓")
                return None

            # 选择最佳轮廓（面积最大且形状合理）
            best_contour = None
            best_score = 0

            h, w = plate_roi.shape[:2]
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 100:  # 过滤小面积
                    continue

                # 计算轮廓的边界矩形
                x, y, w_rect, h_rect = cv2.boundingRect(contour)
                aspect_ratio = w_rect / h_rect

                # 长宽比评分
                if 1.5 <= aspect_ratio <= 8.0:
                    # 综合评分：面积 + 长宽比 + 位置
                    area_score = min(1.0, area / (h * w * 0.2))
                    aspect_score = 1.0 - abs(aspect_ratio - 3.5) / 3.5
                    aspect_score = max(0.0, aspect_score)

                    # 位置评分
                    center_x, center_y = x + w_rect/2, y + h_rect/2
                    img_center_x, img_center_y = w/2, h/2
                    distance = np.sqrt((center_x - img_center_x)**2 + (center_y - img_center_y)**2)
                    max_distance = np.sqrt((w/2)**2 + (h/2)**2)
                    position_score = 1.0 - distance / max_distance

                    total_score = area_score * 0.5 + aspect_score * 0.3 + position_score * 0.2

                    if total_score > best_score:
                        best_score = total_score
                        best_contour = contour
                        print(f"找到更好轮廓，分数: {total_score:.3f}")

            if best_contour is None:
                print("颜色引导矫正未找到合适轮廓")
                return None

            # 获取角点
            corners = self._get_enhanced_corners_from_contour(best_contour)
            if corners is None:
                print("颜色引导矫正角点检测失败")
                return None

            return self._apply_perspective_transform(plate_roi, corners, target_height)

        except Exception as e:
            print(f"颜色引导矫正失败: {e}")
            return None

    def _strategy_edge_based_correction(self, plate_roi, target_height):
        """策略2: 基于边缘检测的矫正"""
        try:
            gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)

            # 多种边缘检测方法
            edges1 = cv2.Canny(gray, 50, 150)
            edges2 = cv2.Canny(gray, 30, 100)
            edges3 = cv2.Canny(gray, 80, 200)

            # 组合边缘
            edges = cv2.bitwise_or(edges1, edges2)
            edges = cv2.bitwise_or(edges, edges3)

            # 形态学操作
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            edges = cv2.morphologyEx(edges, cv2.MORPH_DILATE, kernel, iterations=1)

            # 查找轮廓
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None

            # 筛选轮廓
            valid_contours = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 100:
                    continue

                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                if 2.0 <= aspect_ratio <= 6.0:
                    valid_contours.append(contour)

            if not valid_contours:
                return None

            # 选择最佳轮廓
            best_contour = max(valid_contours, key=cv2.contourArea)

            # 获取角点
            corners = self._get_corners_from_contour(best_contour)
            if corners is None:
                return None

            return self._apply_perspective_transform(plate_roi, corners, target_height)

        except Exception as e:
            print(f"边缘检测矫正失败: {e}")
            return None

    def _strategy_contour_based_correction(self, plate_roi, target_height):
        """策略3: 基于轮廓分析的矫正"""
        try:
            gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)

            # 多种二值化方法
            methods = [
                ("OTSU", lambda img: cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
                ("ADAPTIVE_GAUSSIAN", lambda img: cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)),
                ("ADAPTIVE_MEAN", lambda img: cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)),
            ]

            best_contour = None
            best_score = 0

            for method_name, method_func in methods:
                try:
                    binary = method_func(gray)

                    # 形态学操作
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
                    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

                    # 查找轮廓
                    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                    for contour in contours:
                        area = cv2.contourArea(contour)
                        if area < 200:
                            continue

                        x, y, w, h = cv2.boundingRect(contour)
                        aspect_ratio = w / h

                        if 2.0 <= aspect_ratio <= 6.0:
                            # 计算轮廓质量分数
                            score = area * (1.0 - abs(aspect_ratio - 3.5) / 3.5)
                            if score > best_score:
                                best_score = score
                                best_contour = contour
                                print(f"{method_name} 找到更好轮廓，分数: {score:.1f}")

                except Exception as e:
                    print(f"{method_name} 方法失败: {e}")
                    continue

            if best_contour is None:
                return None

            # 获取角点
            corners = self._get_corners_from_contour(best_contour)
            if corners is None:
                return None

            return self._apply_perspective_transform(plate_roi, corners, target_height)

        except Exception as e:
            print(f"轮廓分析矫正失败: {e}")
            return None

    def _strategy_hough_line_correction(self, plate_roi, target_height):
        """策略4: 基于霍夫直线检测的矫正"""
        try:
            gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)

            # 边缘检测
            edges = cv2.Canny(gray, 50, 150)

            # 霍夫直线检测
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=50)

            if lines is None or len(lines) < 4:
                return None

            # 按角度分组直线
            horizontal_lines = []
            vertical_lines = []

            for line in lines:
                rho, theta = line[0]
                angle = theta * 180 / np.pi

                if 0 <= angle <= 30 or 150 <= angle <= 180:
                    horizontal_lines.append((rho, theta))
                elif 60 <= angle <= 120:
                    vertical_lines.append((rho, theta))

            if len(horizontal_lines) < 2 or len(vertical_lines) < 2:
                return None

            # 选择最长的直线
            horizontal_lines.sort(key=lambda x: abs(x[0]), reverse=True)
            vertical_lines.sort(key=lambda x: abs(x[0]), reverse=True)

            # 计算交点
            corners = []
            for h_line in horizontal_lines[:2]:
                for v_line in vertical_lines[:2]:
                    rho1, theta1 = h_line
                    rho2, theta2 = v_line

                    # 计算交点
                    cos1, sin1 = np.cos(theta1), np.sin(theta1)
                    cos2, sin2 = np.cos(theta2), np.sin(theta2)

                    det = cos1 * sin2 - sin1 * cos2
                    if abs(det) > 1e-6:
                        x = (sin2 * rho1 - sin1 * rho2) / det
                        y = (cos1 * rho2 - cos2 * rho1) / det
                        corners.append([x, y])

            if len(corners) < 4:
                return None

            # 选择最合理的4个角点
            corners = np.array(corners)
            corners = self._order_points(corners)

            return self._apply_perspective_transform(plate_roi, corners, target_height)

        except Exception as e:
            print(f"霍夫直线矫正失败: {e}")
            return None

    def _get_corners_from_contour(self, contour):
        """从轮廓中提取四个角点"""
        try:
            # 多边形逼近
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)

            # 如果逼近的顶点不是4个，尝试调整epsilon
            if len(approx) != 4:
                for factor in [0.01, 0.03, 0.05, 0.08, 0.1, 0.15]:
                    epsilon = factor * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    if len(approx) == 4:
                        break

            if len(approx) == 4:
                return self._order_points(approx.reshape(4, 2))
            else:
                # 使用最小外接矩形
                rect = cv2.minAreaRect(contour)
                box = cv2.boxPoints(rect)
                return self._order_points(box)

        except Exception as e:
            print(f"角点提取失败: {e}")
            return None

    def _apply_perspective_transform(self, plate_roi, corners, target_height):
        """应用透视变换"""
        try:
            # 计算目标尺寸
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
            warped = cv2.warpPerspective(plate_roi, M, (target_width, target_height))

            if warped is not None and warped.shape[0] > 0 and warped.shape[1] > 0:
                # 轻微增强
                enhanced = cv2.convertScaleAbs(warped, alpha=1.1, beta=5)
                return enhanced

                return None

        except Exception as e:
            print(f"透视变换失败: {e}")
            return None

    def _simple_resize_correction(self, plate_roi, target_height):
        """简单缩放矫正（备用方案）"""
        try:
            target_width = int(target_height * 3.5)
            resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
            enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
            return enhanced
        except Exception as e:
            print(f"简单缩放失败: {e}")
            return plate_roi

    def _assess_rectification_quality(self, rectified_image):
        """评估矫正质量"""
        try:
            if rectified_image is None or rectified_image.size == 0:
                return 0.0

            # 转换为灰度图
            gray = cv2.cvtColor(rectified_image, cv2.COLOR_BGR2GRAY)

            # 1. 清晰度评估（拉普拉斯方差）
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            clarity_score = min(1.0, laplacian_var / 100.0)  # 归一化到0-1

            # 2. 对比度评估
            contrast = gray.std()
            contrast_score = min(1.0, contrast / 50.0)  # 归一化到0-1

            # 3. 边缘密度评估
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges) / (edges.shape[0] * edges.shape[1] * 255)
            edge_score = min(1.0, edge_density * 10)  # 归一化到0-1

            # 4. 长宽比评估
            h, w = rectified_image.shape[:2]
            aspect_ratio = w / h
            aspect_score = 1.0 - abs(aspect_ratio - 3.5) / 3.5  # 越接近3.5越好
            aspect_score = max(0.0, aspect_score)

            # 5. 图像完整性评估（检查是否有明显的黑边）
            # 检查四个边是否都是黑色（可能是变换失败）
            border_pixels = np.concatenate([
                gray[0, :],  # 上边
                gray[-1, :], # 下边
                gray[:, 0],  # 左边
                gray[:, -1]  # 右边
            ])
            black_ratio = np.sum(border_pixels < 30) / len(border_pixels)
            integrity_score = 1.0 - black_ratio  # 黑边越少越好

            # 综合评分（加权平均）
            total_score = (
                clarity_score * 0.3 +
                contrast_score * 0.25 +
                edge_score * 0.2 +
                aspect_score * 0.15 +
                integrity_score * 0.1
            )

            print(f"质量评估 - 清晰度:{clarity_score:.3f}, 对比度:{contrast_score:.3f}, "
                  f"边缘:{edge_score:.3f}, 长宽比:{aspect_score:.3f}, 完整性:{integrity_score:.3f}, "
                  f"总分:{total_score:.3f}")

            return total_score

        except Exception as e:
            print(f"质量评估失败: {e}")
            return 0.0

    def recognize_plate(self, image_path):
        """识别图像中的车牌（兼容主程序调用，用于图片检测）"""
        try:
            # 读取图像
            image = _imread_unicode(image_path)
            if image is None:
                print(f"无法读取图像: {image_path}")
                return None, ""

            print(f"成功读取图像: {image_path}, 尺寸: {image.shape}")

            # 第三算法风格：直接整帧定位车牌，使用更严格过滤
            license_plates = self.detect_license_plates(image)
            print(f"检测到 {len(license_plates)} 个车牌")

            if not license_plates:
                # 如果YOLO检测失败，尝试使用备用检测方法
                print("YOLO检测失败，尝试使用备用检测方法...")
                license_plates = self._backup_detection(image)
                if not license_plates:
                    return None, "未检测到车牌"

            # 处理第一个检测到的车牌
            box = license_plates[0]
            plate_text, plate_image_path, corrected_plate_image_path = self.recognize_plate_with_box(image, box)

            # 返回矫正后的图像路径（如果存在）或原始图像路径
            return_path = corrected_plate_image_path if corrected_plate_image_path else plate_image_path

            return return_path, plate_text

        except Exception as e:
            print(f"图像处理失败: {e}")
            import traceback
            traceback.print_exc()
            return None, ""

    def recognize_plate_video(self, image_path):
        """识别图像中的车牌（用于视频检测，不进行矫正）"""
        try:
            # 读取图像
            image = _imread_unicode(image_path)
            if image is None:
                print(f"无法读取图像: {image_path}")
                return None, "", None

            print(f"视频检测 - 成功读取图像: {image_path}, 尺寸: {image.shape}")

            # 第三算法风格：直接整帧定位车牌
            license_plates = self.detect_license_plates(image)
            print(f"视频检测 - 检测到 {len(license_plates)} 个车牌")

            if not license_plates:
                # 如果YOLO检测失败，尝试使用备用检测方法
                print("视频检测 - YOLO检测失败，尝试使用备用检测方法...")
                license_plates = self._backup_detection(image)
                if not license_plates:
                    return None, "未检测到车牌", None

            # 取置信度最高的车牌
            box = max(license_plates, key=lambda x: x[4])
            plate_text, plate_image_path = self.recognize_plate_with_box_no_correction(image, box)

            # 兼容GUI：仅返回4元组坐标，不包含置信度，避免解包报错
            if isinstance(box, (list, tuple)) and len(box) >= 4:
                plate_box = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
            else:
                plate_box = None

            # 返回原始图像路径（不矫正）
            return plate_image_path, plate_text, plate_box

        except Exception as e:
            print(f"视频检测 - 图像处理失败: {e}")
            import traceback
            traceback.print_exc()
            return None, "", None

    def recognize_plate_with_box(self, image, box):
        """识别指定区域的车牌（用于图片检测，会进行矫正）"""
        try:
            x1, y1, x2, y2, confidence = box

            # 裁剪车牌区域
            plate_roi = image[y1:y2, x1:x2]
            print(f"裁剪车牌区域: {plate_roi.shape}")

            if plate_roi.size == 0:
                print("裁剪的车牌区域为空")
                return "", None, None

            # 保存原始裁剪的车牌图像
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
                temp_path = temp_file.name
                cv2.imwrite(temp_path, plate_roi)
                print(f"保存原始车牌图像: {temp_path}")

            # 检查文件是否成功保存
            if not os.path.exists(temp_path) or os.path.getsize(temp_path) == 0:
                print("原始车牌图像保存失败")
                return "", None, None

            # 进行车牌矫正
            corrected_plate = self.enhanced_plate_rectification(plate_roi)

            corrected_plate_path = None
            if corrected_plate is not None:
                # 保存矫正后的车牌图像
                with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
                    corrected_plate_path = temp_file.name
                    cv2.imwrite(corrected_plate_path, corrected_plate)
                    print(f"保存矫正后车牌图像: {corrected_plate_path}")

                # 检查文件是否成功保存
                if not os.path.exists(corrected_plate_path) or os.path.getsize(corrected_plate_path) == 0:
                    print("矫正后车牌图像保存失败")
                    corrected_plate_path = None

            # 使用矫正后的图像进行OCR识别
            if corrected_plate is not None:
                plate_text = self.recognize_plate_text(corrected_plate)
                print(f"使用矫正后图像识别结果: {plate_text}")
            else:
                # 如果矫正失败，使用原始图像
                plate_text = self.recognize_plate_text(plate_roi)
                print(f"使用原始图像识别结果: {plate_text}")

            return plate_text, temp_path, corrected_plate_path

        except Exception as e:
            print(f"车牌识别失败: {e}")
            return "", None, None

    def recognize_plate_with_box_no_correction(self, image, box):
        """识别指定区域的车牌（用于视频检测，不进行矫正）"""
        try:
            x1, y1, x2, y2, confidence = box

            # 裁剪车牌区域
            plate_roi = image[y1:y2, x1:x2]
            print(f"视频检测 - 裁剪车牌区域: {plate_roi.shape}")

            if plate_roi.size == 0:
                print("裁剪的车牌区域为空")
                return "", None

            # 保存原始裁剪的车牌图像（不进行矫正）
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
                temp_path = temp_file.name
                cv2.imwrite(temp_path, plate_roi)
                print(f"视频检测 - 保存原始车牌图像: {temp_path}")

            # 检查文件是否成功保存
            if not os.path.exists(temp_path) or os.path.getsize(temp_path) == 0:
                print("原始车牌图像保存失败")
                return "", None

            # 直接使用原始图像进行OCR识别（不矫正）
            plate_text = self.recognize_plate_text(plate_roi)
            print(f"视频检测 - 使用原始图像识别结果: {plate_text}")

            return plate_text, temp_path

        except Exception as e:
            print(f"车牌识别失败: {e}")
            return "", None, None

    def process_image(self, image_path):
        """处理单张图像，检测并识别车牌"""
        try:
            # 读取图像
            image = _imread_unicode(image_path)
            if image is None:
                print(f"无法读取图像: {image_path}")
                return []

            print(f"成功读取图像: {image_path}, 尺寸: {image.shape}")

            # 检测车牌
            license_plates = self.detect_license_plates(image)
            print(f"检测到 {len(license_plates)} 个车牌")

            results = []

            for i, box in enumerate(license_plates):
                print(f"\n处理第 {i+1} 个车牌...")

                # 识别车牌
                plate_text, plate_image_path, corrected_plate_image_path = self.recognize_plate_with_box(image, box)

                if plate_text:
                    results.append({
                        'plate_text': plate_text,
                        'confidence': box[4],
                        'plate_image_path': plate_image_path,
                        'corrected_plate_image_path': corrected_plate_image_path,
                        'box': box
                    })
                    print(f"识别成功: {plate_text}")
                else:
                    print("识别失败")

            return results

        except Exception as e:
            print(f"图像处理失败: {e}")
            return []

def detect_plate_color(plate_image):
    """检测车牌颜色"""
    if plate_image is None or plate_image.size == 0:
        return "未知"

    hsv = cv2.cvtColor(plate_image, cv2.COLOR_BGR2HSV)

    # 蓝色范围（BGR->HSV），根据实际数据可微调
    lower_blue = np.array([100, 60, 50])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # 绿色范围（新能源绿色），根据实际数据可微调
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    total_pixels = plate_image.shape[0] * plate_image.shape[1]
    if total_pixels == 0:
        return "未知"

    blue_ratio = float(np.count_nonzero(mask_blue)) / total_pixels
    green_ratio = float(np.count_nonzero(mask_green)) / total_pixels

    # 比例阈值，可按数据分布调整
    if blue_ratio > 0.15 and blue_ratio > green_ratio:
        return "蓝牌"
    if green_ratio > 0.15 and green_ratio > blue_ratio:
        return "绿牌"
    return "未知"


def _order_points(pts):
    """对四个角点进行排序：左上、右上、右下、左下"""
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect

def _assess_rectification_quality(image):
    """评估车牌矫正质量"""
    try:
        if image is None or image.size == 0:
            return 0.0

        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 1. 清晰度评估（拉普拉斯方差）
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        clarity_score = min(1.0, laplacian_var / 1000.0)  # 归一化到0-1

        # 2. 对比度评估
        contrast = gray.std()
        contrast_score = min(1.0, contrast / 100.0)  # 归一化到0-1

        # 3. 边缘密度评估
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        edge_score = min(1.0, edge_density * 10)  # 归一化到0-1

        # 4. 长宽比评估
        h, w = image.shape[:2]
        aspect_ratio = w / h
        # 理想的车牌长宽比约为3.5:1
        aspect_score = 1.0 - abs(aspect_ratio - 3.5) / 3.5
        aspect_score = max(0.0, aspect_score)

        # 综合评分
        total_score = (clarity_score * 0.4 + contrast_score * 0.3 +
                      edge_score * 0.2 + aspect_score * 0.1)

        return total_score

    except Exception as e:
        print(f"质量评估失败: {e}")
        return 0.5  # 默认中等质量

def contour_based_plate_correction(bgr, target_height: int = 240):
    """基于轮廓检测的车牌矫正"""
    try:
        print("开始基于轮廓的车牌矫正...")

        # 1. 图像预处理：灰度化、二值化、降噪
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        print(f"灰度化完成，尺寸: {gray.shape}")

        # 高斯模糊去噪
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 尝试多种二值化方法
        binary_methods = []

        # 方法1：自适应阈值
        binary1 = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 11, 2)
        binary_methods.append(("自适应阈值", binary1))

        # 方法2：OTSU阈值
        _, binary2 = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary_methods.append(("OTSU阈值", binary2))

        # 方法3：固定阈值
        _, binary3 = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
        binary_methods.append(("固定阈值", binary3))

        # 方法4：边缘检测
        edges = cv2.Canny(blurred, 50, 150)
        binary_methods.append(("边缘检测", edges))

        # 选择最佳的二值化结果
        best_binary = None
        best_contour_count = 0

        for method_name, binary in binary_methods:
            # 形态学操作
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

            # 查找轮廓
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # 筛选合理的轮廓数量
            valid_contours = 0
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 100:  # 基本面积过滤
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h
                    if 1.0 <= aspect_ratio <= 10.0:  # 基本宽高比过滤
                        valid_contours += 1

            print(f"{method_name}: 找到 {len(contours)} 个轮廓，其中 {valid_contours} 个有效")

            if valid_contours > best_contour_count:
                best_contour_count = valid_contours
                best_binary = closed

        if best_binary is None:
            print("所有二值化方法都失败，使用默认方法")
            best_binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                              cv2.THRESH_BINARY, 11, 2)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            best_binary = cv2.morphologyEx(best_binary, cv2.MORPH_CLOSE, kernel)

        # 2. 查找轮廓
        contours, _ = cv2.findContours(best_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print(f"找到 {len(contours)} 个轮廓")

        if not contours:
            print("未找到轮廓")
            return None

        # 3. 筛选可能的车牌轮廓 - 降低面积阈值
        plate_contours = []
        h, w = bgr.shape[:2]
        min_area = max(100, (h * w) * 0.01)  # 动态计算最小面积，至少为图像面积的1%
        max_area = (h * w) * 0.8  # 最大面积为图像面积的80%

        print(f"面积筛选范围: {min_area:.0f} - {max_area:.0f}")

        for contour in contours:
            # 计算轮廓面积
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:  # 面积太小或太大，跳过
                continue

            # 计算轮廓的边界矩形
            x, y, w_rect, h_rect = cv2.boundingRect(contour)
            aspect_ratio = w_rect / h_rect

            # 车牌通常宽高比在2.0-6.0之间，放宽条件
            if 1.5 <= aspect_ratio <= 8.0:
                plate_contours.append((contour, area, aspect_ratio))
                print(f"候选轮廓: 面积={area:.0f}, 宽高比={aspect_ratio:.2f}")

        if not plate_contours:
            print("未找到符合车牌特征的轮廓，尝试更宽松的条件...")
            # 更宽松的筛选条件
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 50:  # 进一步降低面积阈值
                    continue

                x, y, w_rect, h_rect = cv2.boundingRect(contour)
                aspect_ratio = w_rect / h_rect

                # 更宽松的宽高比条件
                if 1.0 <= aspect_ratio <= 10.0:
                    plate_contours.append((contour, area, aspect_ratio))
                    print(f"宽松条件候选轮廓: 面积={area:.0f}, 宽高比={aspect_ratio:.2f}")

        if not plate_contours:
            print("仍然未找到符合车牌特征的轮廓")
            return None

        # 4. 选择最佳轮廓（面积最大且宽高比合理）
        plate_contours.sort(key=lambda x: x[1], reverse=True)  # 按面积排序
        best_contour = plate_contours[0][0]
        print(f"选择最佳轮廓，面积: {plate_contours[0][1]:.0f}")

        # 5. 多边形逼近 - 改进的逼近策略
        epsilon = 0.02 * cv2.arcLength(best_contour, True)
        approx = cv2.approxPolyDP(best_contour, epsilon, True)

        print(f"多边形逼近得到 {len(approx)} 个顶点")

        # 如果逼近的顶点不是4个，尝试调整epsilon
        if len(approx) != 4:
            print("尝试调整epsilon重新逼近...")
            for factor in [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.1]:
                epsilon = factor * cv2.arcLength(best_contour, True)
                approx = cv2.approxPolyDP(best_contour, epsilon, True)
                print(f"epsilon={factor}: 得到{len(approx)}个顶点")
                if len(approx) == 4:
                    print(f"调整epsilon={factor}后得到4个顶点")
                    break
                elif len(approx) > 4:
                    # 如果顶点太多，继续尝试更小的epsilon
                    continue
                elif len(approx) < 4:
                    # 如果顶点太少，尝试更大的epsilon
                    continue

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

            # 评估矫正质量
            quality_score = _assess_rectification_quality(enhanced)
            print(f"透视矫正完成，输出尺寸: {enhanced.shape}, 质量评分: {quality_score:.2f}")

            # 如果质量评分太低，尝试其他方法
            if quality_score < 0.3:
                print("矫正质量较低，尝试改进...")
                # 尝试不同的目标尺寸
                for scale in [0.8, 1.2, 1.5]:
                    new_height = int(target_height * scale)
                    new_width = int(new_height * 3.5)

                    dst_points_scaled = np.array([
                        [0, 0],
                        [new_width - 1, 0],
                        [new_width - 1, new_height - 1],
                        [0, new_height - 1]
                    ], dtype="float32")

                    M_scaled = cv2.getPerspectiveTransform(corners.astype(np.float32), dst_points_scaled)
                    warped_scaled = cv2.warpPerspective(bgr, M_scaled, (new_width, new_height))

                    if warped_scaled is not None:
                        enhanced_scaled = cv2.convertScaleAbs(warped_scaled, alpha=1.1, beta=5)
                        quality_scaled = _assess_rectification_quality(enhanced_scaled)
                        print(f"缩放比例 {scale}: 质量评分 {quality_scaled:.2f}")

                        if quality_scaled > quality_score:
                            enhanced = enhanced_scaled
                            quality_score = quality_scaled
                            print(f"使用改进的矫正结果，质量评分: {quality_score:.2f}")

            return enhanced
        else:
            print("透视变换失败")
            return None

    except Exception as e:
        print(f"透视矫正失败: {e}")
        return None


def rectify_plate_image(bgr, target_height: int = 240):
    """车牌图像矫正主函数"""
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


def simple_plate_rectification(bgr, target_height: int = 240):
    """简化的车牌矫正方法"""
    try:
        print("使用简化车牌矫正方法...")

        h, w = bgr.shape[:2]
        print(f"原始车牌尺寸: {w}x{h}")

        # 如果图像太小，先放大
        if h < 50 or w < 120:
            scale_factor = 2.0
            new_w = int(w * scale_factor)
            new_h = int(h * scale_factor)
            bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            print(f"放大后尺寸: {new_w}x{new_h}")
            h, w = new_h, new_w

        # 计算目标尺寸，保持宽高比
        aspect_ratio = w / h

        # 车牌通常是横向的，宽高比约3-4:1
        if aspect_ratio > 2.0:  # 横向车牌
            new_h = target_height
            new_w = int(new_h * aspect_ratio)
        else:  # 竖向或接近正方形
            new_w = int(target_height * 3.5)  # 假设标准车牌比例
            new_h = int(new_w / aspect_ratio)

        # 限制尺寸范围
        new_w = max(200, min(new_w, 1000))
        new_h = max(60, min(new_h, 400))

        print(f"目标尺寸: {new_w}x{new_h}")

        # 调整尺寸
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        # 轻微增强对比度
        enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)

        print(f"简化矫正完成，输出尺寸: {enhanced.shape}")
        return enhanced

    except Exception as e:
        print(f"简化矫正失败: {e}")
        return bgr

def resize_plate_image(bgr, target_height: int = 240):
    """简单的图像缩放函数（备用）"""
    return simple_plate_rectification(bgr, target_height)


# 创建全局实例
_detector = LicensePlatePaddleOCR()

def recognize_plate(image_path):
    """全局函数，供主程序调用（用于图片检测）"""
    return _detector.recognize_plate(image_path)

def recognize_plate_video(image_path):
    """全局函数，供主程序调用（用于视频检测，不进行矫正）"""
    return _detector.recognize_plate_video(image_path)

def recognize_plate_with_box(image_path):
    """全局函数，供主程序调用"""
    try:
        print(f"开始处理图像: {image_path}")

        # 读取图像
        image = _imread_unicode(image_path)
        if image is None:
            print(f"无法读取图像: {image_path}")
            return None, "检测失败: 无法读取图像", None, ""

        print(f"成功读取图像，尺寸: {image.shape}")

        # 检测车牌
        license_plates = _detector.detect_license_plates(image)
        print(f"检测到 {len(license_plates)} 个车牌")

        if not license_plates:
            # 尝试备用检测方法
            print("YOLO检测失败，尝试备用检测方法...")
            license_plates = _detector._backup_detection(image)
            if not license_plates:
                print("所有检测方法都失败")
                return None, "未检测到车牌", None, ""

        # 选择置信度最高的车牌
        best_plate = max(license_plates, key=lambda x: x[4])
        x1, y1, x2, y2, confidence = best_plate
        print(f"选择最佳车牌: ({x1}, {y1}, {x2}, {y2}), 置信度: {confidence:.3f}")

        # 提取车牌区域
        plate_roi = image[y1:y2, x1:x2]
        print(f"车牌区域尺寸: {plate_roi.shape}")

        # 使用新的车牌矫正函数
        corrected_plate = rectify_plate_image(plate_roi)
        if corrected_plate is None:
            corrected_plate = plate_roi
            print("车牌矫正失败，使用原始区域")
        else:
            print("车牌矫正成功")

        # 保存矫正后的车牌图像
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
        temp_file.close()  # 关闭文件句柄，避免Windows下的文件占用问题
        cv2.imwrite(temp_file.name, corrected_plate)
        corrected_plate_path = temp_file.name
        print(f"保存矫正后车牌图像: {corrected_plate_path}")

        # 识别车牌文字
        plate_text = _detector.recognize_plate_text(corrected_plate)
        print(f"识别结果: {plate_text}")

        # 检测车牌颜色
        plate_color = detect_plate_color(corrected_plate)
        print(f"车牌颜色: {plate_color}")

        return corrected_plate_path, plate_text, (x1, y1, x2, y2), plate_color

    except Exception as e:
        print(f"识别失败: {e}")
        import traceback
        traceback.print_exc()
        return None, f"识别失败: {e}", None, ""

def create_license_plate_paddleocr_instance():
    """创建LicensePlatePaddleOCR实例"""
    return LicensePlatePaddleOCR()

# 测试代码
if __name__ == "__main__":
    # 创建实例
    detector = LicensePlatePaddleOCR()

    # 测试图像路径
    test_image_path = "test_image.jpg"

    if os.path.exists(test_image_path):
        # 测试识别
        plate_img_path, plate_text = detector.recognize_plate(test_image_path)
        print(f"识别结果: {plate_text}")
    else:
        print("测试图像不存在")