import os
import builtins as _builtins  # 控制台输出控制
import importlib
import importlib.util
import cv2
from project_utils import write_temporary_image

# ========== 控制台输出：默认静默，仅在需要时开启 ==========
VERBOSE = False

def set_verbose(enabled: bool) -> None:
    """设置本算法模块的控制台输出是否详细。默认关闭。"""
    global VERBOSE, print
    VERBOSE = bool(enabled)
    print = _builtins.print if VERBOSE else (lambda *args, **kwargs: None)

# 默认静默
print = (lambda *args, **kwargs: None)
import numpy as np
import warnings
import os as _os

# 静默所有运行时警告（包含 PyTorch align_corners、Paddle ccache 等）
warnings.filterwarnings("ignore")
_os.environ.setdefault("PYTHONWARNINGS", "ignore")


# 单例缓存，避免重复加载权重
_SYSTEM = None


def _get_repo_root() -> str:

    cwd = os.path.dirname(os.path.abspath(__file__))
    # 1) 环境变量显式指定
    env_root = os.environ.get('MTCNN_LPR_ROOT')
    if env_root and os.path.isdir(env_root):
        return env_root
    # 2) 恢复到项目中的原始子仓库目录（你刚放回来的目录）
    repo_root = os.path.join(cwd, 'License_Plate_Detection_Pytorch-master')
    if os.path.isdir(repo_root):
        return repo_root
    # 3) 兜底：使用精简目录
    compact = os.path.join(cwd, 'third_algo_assets')
    return compact


def _get_system():
    global _SYSTEM
    if _SYSTEM is None:
        try:
            print("开始初始化MTCNN系统...")
            repo_root = _get_repo_root()
            print(f"仓库根目录: {repo_root}")

            # 内置最小可用实现，直接使用子仓库模块
            import sys
            sys.path.append(os.path.join(repo_root, 'LPRNet'))
            sys.path.append(os.path.join(repo_root, 'MTCNN'))
            # 若精简目录缺少 __init__.py，则补齐，确保可作为包导入
            try:
                for pkg in [
                    os.path.join(repo_root, 'LPRNet', 'model'),
                    os.path.join(repo_root, 'MTCNN', 'model'),
                    os.path.join(repo_root, 'MTCNN', 'utils'),
                ]:
                    init_py = os.path.join(pkg, '__init__.py')
                    if os.path.isdir(pkg) and not os.path.exists(init_py):
                        with open(init_py, 'w', encoding='utf-8') as f:
                            f.write('')
            except Exception as _:
                pass
            print("路径添加成功")

            # 兼容子仓库里 "from utils.util import *" 的导入写法
            try:
                import importlib as _il
                # 添加MTCNN/utils目录到sys.path
                mtcnn_utils_path = os.path.join(repo_root, 'MTCNN', 'utils')
                if mtcnn_utils_path not in sys.path:
                    sys.path.insert(0, mtcnn_utils_path)

                # 尝试导入utils.util模块
                _utils_pkg = _il.import_module('util')
                sys.modules.setdefault('utils.util', _utils_pkg)
                print("utils模块导入成功")
            except Exception as e:
                print(f"utils模块导入失败: {e}")
                # 如果导入失败，尝试直接设置模块别名
                try:
                    import importlib.util
                    util_path = os.path.join(repo_root, 'MTCNN', 'utils', 'util.py')
                    spec = importlib.util.spec_from_file_location("utils.util", util_path)
                    utils_util = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(utils_util)
                    sys.modules['utils.util'] = utils_util
                    print("通过文件路径导入utils模块成功")
                except Exception as e2:
                    print(f"通过文件路径导入utils模块也失败: {e2}")

            import torch  # type: ignore
            print(f"PyTorch版本: {torch.__version__}, 设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

            # 子仓库结构为 LPRNet/model/LPRNET.py 与 STN.py
            from model.LPRNET import LPRNet as _LPRNET  # type: ignore
            from model.STN import STNet as _STNet  # type: ignore
            from LPRNet_Test import CHARS as _CHARS, decode as _decode  # type: ignore

            # 在导入MTCNN之前，确保utils模块可以正确导入
            # 临时修改sys.path，让MTCNN.py可以找到utils.util
            original_path = sys.path.copy()
            mtcnn_path = os.path.join(repo_root, 'MTCNN')
            if mtcnn_path in sys.path:
                sys.path.remove(mtcnn_path)
            sys.path.insert(0, mtcnn_path)
            # 重要：清除先前导入的“model”包，避免与 LPRNet 的 model 冲突
            try:
                import sys as _sys_mod
                if 'model' in _sys_mod.modules:
                    del _sys_mod.modules['model']
            except Exception:
                pass

            try:
                from MTCNN import create_mtcnn_net as _create_mtcnn_net  # type: ignore
            finally:
                # 恢复原始路径
                sys.path = original_path
            print("所有模型模块导入成功")
        except Exception as e:
            print(f"MTCNN系统初始化失败: {e}")
            import traceback
            traceback.print_exc()
            raise

        class LicensePlateSystem:
            def __init__(self, repo_root: str):
                try:
                    print("开始初始化LicensePlateSystem...")
                    self.repo_root = repo_root
                    # 跨平台选择计算设备：CUDA(Windows/带N卡) > MPS(macOS Apple Silicon) > CPU
                    self.device = torch.device('cpu')
                    if torch.cuda.is_available():
                        self.device = torch.device('cuda:0')
                    else:
                        try:
                            if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
                                self.device = torch.device('mps')
                        except Exception:
                            pass
                    print(f"使用设备: {self.device}")
                    # 暴露与子仓库 main.py 一致的 MTCNN 检测入口
                    self.create_mtcnn_net = _create_mtcnn_net

                    # 模型
                    print("创建LPRNet模型...")
                    self.lprnet = _LPRNET(class_num=len(_CHARS), dropout_rate=0).to(self.device)
                    print("创建STN模型...")
                    self.stn = _STNet().to(self.device)

                    # 权重
                    lprnet_path = os.path.join(repo_root, 'LPRNet/weights/Final_LPRNet_model.pth')
                    stn_path = os.path.join(repo_root, 'LPRNet/weights/Final_STN_model.pth')
                    print(f"加载LPRNet权重: {lprnet_path}")
                    print(f"加载STN权重: {stn_path}")

                    if not os.path.exists(lprnet_path):
                        raise FileNotFoundError(f"LPRNet权重文件不存在: {lprnet_path}")
                    if not os.path.exists(stn_path):
                        raise FileNotFoundError(f"STN权重文件不存在: {stn_path}")

                    self.lprnet.load_state_dict(torch.load(lprnet_path, map_location=lambda s, l: s))
                    self.lprnet.eval()
                    print("LPRNet权重加载成功")

                    self.stn.load_state_dict(torch.load(stn_path, map_location=lambda s, l: s))
                    self.stn.eval()
                    print("STN权重加载成功")
                    print("LicensePlateSystem初始化完成")
                except Exception as e:
                    print(f"LicensePlateSystem初始化失败: {e}")
                    import traceback
                    traceback.print_exc()
                    raise

            def _preprocess_for_detection(self, img):
                """轻度增强：去噪 + CLAHE 提升对比度（适配夜景/反光）。失败则原图返回。"""
                try:
                    denoise = cv2.GaussianBlur(img, (3, 3), 0)
                    lab = cv2.cvtColor(denoise, cv2.COLOR_BGR2LAB)
                    l, a, b = cv2.split(lab)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    l2 = clahe.apply(l)
                    lab2 = cv2.merge((l2, a, b))
                    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
                    return out
                except Exception:
                    return img

            def _detect_license_plates_optimized(self, img):
                """优化的车牌检测函数，专门针对车牌特征调整参数"""
                import torch
                import utils.util as util_module

                h, w = img.shape[:2]
                print(f"图像尺寸: {w}x{h}")

                # 稳健尺度与最小尺寸：避免过小卷积输入与过多噪声
                if h < 1000 or w < 1000:  # 小图像
                    scales = (2.0, 2.5, 3.0)
                    min_sizes = [(40, 12), (50, 15), (50, 15)]
                    print("检测到小图像，使用(2.0, 2.5, 3.0)与较保守的最小尺寸")
                else:  # 大图像
                    scales = (1.0, 1.5, 2.0)
                    min_sizes = [(40, 12), (50, 15), (60, 18)]
                    print("检测到大图像，使用(1.0, 1.5, 2.0)")

                bboxes = None

                def _blue_ratio(bgr_roi):
                    try:
                        hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
                        mask = cv2.inRange(hsv, (90, 60, 60), (140, 255, 255))
                        return float(np.sum(mask) // 255) / (mask.shape[0] * mask.shape[1] + 1e-6)
                    except Exception:
                        return 0.0

                for i, scale in enumerate(scales):
                    try:
                        work = self._preprocess_for_detection(img)
                        if scale != 1.0:
                            h_work, w_work = work.shape[:2]
                            work = cv2.resize(work, (int(w_work * scale), int(h_work * scale)), interpolation=cv2.INTER_CUBIC)

                        min_size = min_sizes[i] if i < len(min_sizes) else min_sizes[-1]
                        print(f"尝试尺度 {scale}，最小尺寸 {min_size}")

                        # 使用优化的PNet检测
                        pnet_bboxes = self._detect_pnet_optimized(work, min_size)

                        if pnet_bboxes is not None and len(pnet_bboxes) > 0:
                            print(f"PNet在尺度 {scale} 下检测到 {len(pnet_bboxes)} 个候选区域")
                            # 使用优化的ONet检测
                            onet_bboxes = self._detect_onet_optimized(work, pnet_bboxes)

                            if onet_bboxes is not None and len(onet_bboxes) > 0:
                                # 形状、面积与颜色过滤
                                filtered = []
                                for bb in onet_bboxes:
                                    x1, y1, x2, y2, score = bb[:5]
                                    wbb = max(1, x2 - x1 + 1)
                                    hbb = max(1, y2 - y1 + 1)
                                    # 最小宽度约束，避免极小噪声
                                    if wbb < 80:
                                        continue
                                    aspect = wbb / float(hbb)
                                    area = wbb * hbb
                                    if not (2.6 <= aspect <= 4.2 and area >= 90 * 24):
                                        continue
                                    # 蓝牌先验：框中蓝色占比
                                    roi = work[int(y1):int(y2)+1, int(x1):int(x2)+1]
                                    if roi.size > 0:
                                        blue_p = _blue_ratio(roi)
                                        if blue_p < 0.15:
                                            continue
                                    filtered.append(bb)
                                if len(filtered) == 0:
                                    print("ONet输出全部被形状/颜色过滤，继续下一个尺度")
                                    continue
                                bboxes = np.array(filtered)
                                print(f"ONet在尺度 {scale} 下最终保留 {bboxes.shape[0]} 个目标")
                                break
                            else:
                                print(f"ONet在尺度 {scale} 下未检测到有效目标")
                        else:
                            print(f"PNet在尺度 {scale} 下未检测到候选区域")
                    except Exception as e:
                        print(f"尺度 {scale} 检测失败: {e}")
                        continue

                return bboxes

            def _detect_pnet_optimized(self, image, min_lp_size):
                """优化的PNet检测，降低阈值提高车牌检测敏感度"""
                import torch
                import math
                import numpy as np
                import utils.util as util_module  # type: ignore
                from model.MTCNN_nets import PNet  # type: ignore

                # 稳健阈值
                thresholds = 0.35
                nms_thresholds = 0.5

                # 加载PNet模型
                pnet = PNet().to(self.device)
                pnet_path = os.path.join(self.repo_root, 'MTCNN/weights/pnet_Weights')
                pnet.load_state_dict(torch.load(pnet_path, map_location=lambda storage, loc: storage))
                pnet.eval()

                height, width, channel = image.shape
                min_height, min_width = height, width

                factor = 0.707  # sqrt(0.5)
                scales = []

                factor_count = 0
                while min_height > min_lp_size[1] and min_width > min_lp_size[0]:
                    scales.append(factor ** factor_count)
                    min_height *= factor
                    min_width *= factor
                    factor_count += 1

                bounding_boxes = []

                with torch.no_grad():
                    for scale in scales:
                        sw, sh = math.ceil(width * scale), math.ceil(height * scale)
                        img = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_LINEAR)
                        img = torch.FloatTensor(util_module.preprocess(img)).to(self.device)
                        offset, prob = pnet(img)
                        probs = prob.cpu().data.numpy()[0, 1, :, :]
                        offsets = offset.cpu().data.numpy()

                        # 滑动窗口（与子仓库保持一致）
                        stride, cell_size = (2, 5), (12, 44)
                        inds = np.where(probs > thresholds)

                        if inds[0].size == 0:
                            boxes = None
                        else:
                            tx1, ty1, tx2, ty2 = [offsets[0, i, inds[0], inds[1]] for i in range(4)]
                            offsets = np.array([tx1, ty1, tx2, ty2])
                            score = probs[inds[0], inds[1]]

                            bounding_box = np.vstack([
                                np.round((stride[1] * inds[1] + 1.0) / scale),
                                np.round((stride[0] * inds[0] + 1.0) / scale),
                                np.round((stride[1] * inds[1] + 1.0 + cell_size[1]) / scale),
                                np.round((stride[0] * inds[0] + 1.0 + cell_size[0]) / scale),
                                score, offsets])
                            boxes = bounding_box.T
                            keep = util_module.nms(boxes[:, 0:5], overlap_threshold=0.5)
                            boxes = boxes[keep]

                        bounding_boxes.append(boxes)

                # 收集所有尺度的检测结果
                bounding_boxes = [i for i in bounding_boxes if i is not None]

                if bounding_boxes != []:
                    bounding_boxes = np.vstack(bounding_boxes)
                    keep = util_module.nms(bounding_boxes[:, 0:5], nms_thresholds)
                    bounding_boxes = bounding_boxes[keep]
                else:
                    bounding_boxes = np.zeros((1, 9))

                # 使用偏移量校正边界框
                bboxes = util_module.calibrate_box(bounding_boxes[:, 0:5], bounding_boxes[:, 5:])
                bboxes[:, 0:4] = np.round(bboxes[:, 0:4])

                return bboxes

            def _detect_onet_optimized(self, image, bboxes):
                """优化的ONet检测，稳健阈值，减少误检"""
                import torch
                import numpy as np
                import utils.util as util_module  # type: ignore
                from model.MTCNN_nets import ONet  # type: ignore

                thresholds = 0.3
                nms_thresholds = 0.5
                size = (94, 24)

                # 加载ONet模型
                onet = ONet().to(self.device)
                onet_path = os.path.join(self.repo_root, 'MTCNN/weights/onet_Weights')
                onet.load_state_dict(torch.load(onet_path, map_location=lambda storage, loc: storage))
                onet.eval()

                height, width, channel = image.shape
                num_boxes = len(bboxes)

                if num_boxes == 0:
                    return np.array([])

                [dy, edy, dx, edx, y, ey, x, ex, w, h] = util_module.correct_bboxes(bboxes, width, height)
                img_boxes = np.zeros((num_boxes, 3, size[1], size[0]))

                for i in range(num_boxes):
                    img_box = np.zeros((h[i], w[i], 3))
                    img_box[dy[i]:(edy[i] + 1), dx[i]:(edx[i] + 1), :] = \
                        image[y[i]:(ey[i] + 1), x[i]:(ex[i] + 1), :]
                    img_box = cv2.resize(img_box, size, interpolation=cv2.INTER_LINEAR)
                    img_boxes[i, :, :, :] = util_module.preprocess(img_box)

                img_boxes = torch.FloatTensor(img_boxes).to(self.device)
                offset, prob = onet(img_boxes)
                offsets = offset.cpu().data.numpy()
                probs = prob.cpu().data.numpy()

                keep = np.where(probs[:, 1] > thresholds)[0]
                bboxes = bboxes[keep]
                bboxes[:, 4] = probs[keep, 1].reshape((-1,))
                offsets = offsets[keep]

                bboxes = util_module.calibrate_box(bboxes, offsets)
                keep = util_module.nms(bboxes, nms_thresholds, mode='min')
                bboxes = bboxes[keep]
                bboxes[:, 0:4] = np.round(bboxes[:, 0:4])

                return bboxes

            # 已移除：未被基础赛调用的调试型端到端函数 detect_and_recognize

        _SYSTEM = LicensePlateSystem(repo_root=repo_root)
    return _SYSTEM


def _clean_plate_text(text):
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
    if not _validate_plate_number(cleaned_text):
        # 尝试提取车牌模式：省份简称 + 字母 + 数字
        import re
        # 匹配车牌模式：省份简称 + 字母 + 数字组合
        plate_pattern = r'[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9]{4,6}'
        matches = re.findall(plate_pattern, cleaned_text)
        if matches:
            # 选择最长的匹配结果
            best_match = max(matches, key=len)
            if _validate_plate_number(best_match):
                print(f"原始识别: {text} -> 提取车牌: {best_match}")
                return best_match

    # 验证是否为有效车牌格式
    if _validate_plate_number(cleaned_text):
        print(f"原始识别: {text} -> 清理后: {cleaned_text}")
        return cleaned_text
    else:
        print(f"原始识别: {text} -> 无效车牌格式，返回空")
        return ""

def _validate_plate_number(text):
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

def detect_plate_color(plate_bgr) -> str:
    """简易HSV颜色判断：蓝/绿/黄/未知。"""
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
        return color if areas[color] >= 50 else ''
    except Exception:
        return ''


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


def _color_guided_plate_corners(bgr):
    """在车牌ROI内，使用颜色掩膜+边缘/轮廓，尽量得到4个角点。

    返回: ndarray(4,2) 或 None
    """
    try:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # 蓝/绿掩膜（取更大者）
        blue = cv2.inRange(hsv, (90, 60, 60), (140, 255, 255))
        green = cv2.inRange(hsv, (35, 60, 60), (85, 255, 255))
        mask = blue if np.sum(blue) >= np.sum(green) else green

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # 边缘+膨胀
        edges = cv2.Canny(mask, 60, 150)
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        h, w = bgr.shape[:2]
        roi_area = float(h * w)

        # 选面积大的若干候选，按优先级检查四边形
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.05 * roi_area:
                continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                corners = _order_points(approx.reshape(4, 2).astype(np.float32))
                # 形状约束
                bw = max(1.0, np.linalg.norm(corners[1] - corners[0]))
                bh = max(1.0, np.linalg.norm(corners[3] - corners[0]))
                ratio = bw / bh
                if 2.2 <= ratio <= 5.5:
                    return corners

        # 退化：最小外接矩形
        best = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(best)
        box = cv2.boxPoints(rect)
        return _order_points(box.astype(np.float32))
    except Exception:
        return None


def _rectify_roi_by_corners(bgr, target_height: int = 240):
    """根据角点执行透视矫正，失败返回None。"""
    corners = _color_guided_plate_corners(bgr)
    if corners is None:
        return None
    target_width = int(target_height * 3.5)
    dst = np.array([[0, 0], [target_width - 1, 0],
                    [target_width - 1, target_height - 1], [0, target_height - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    warped = cv2.warpPerspective(bgr, M, (target_width, target_height))
    if warped is None or warped.size == 0:
        return None
    enhanced = cv2.convertScaleAbs(warped, alpha=1.1, beta=5)
    return enhanced


def _rectify_by_color_mask(bgr, target_height: int = 240):
    """仅用颜色掩膜(蓝/绿)寻找最大连通区域的最小外接矩形进行透视，
    在很多场景下比灰度阈值更稳。失败返回None。
    """
    try:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        blue = cv2.inRange(hsv, (90, 60, 60), (140, 255, 255))
        green = cv2.inRange(hsv, (35, 60, 60), (85, 255, 255))
        mask = blue if np.sum(blue) >= np.sum(green) else green
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        h, w = bgr.shape[:2]
        roi_area = float(h * w)
        best = max(contours, key=cv2.contourArea)
        if cv2.contourArea(best) < max(200.0, 0.02 * roi_area):
            return None
        rect = cv2.minAreaRect(best)
        box = cv2.boxPoints(rect)
        corners = _order_points(box.astype(np.float32))
        # 比例约束
        bw = max(1.0, np.linalg.norm(corners[1] - corners[0]))
        bh = max(1.0, np.linalg.norm(corners[3] - corners[0]))
        ratio = bw / bh
        if not (2.0 <= ratio <= 7.0):
            return None
        # 保持原始比例，但限制在合理范围内
        if 2.5 <= ratio <= 4.5:
            target_width = int(target_height * ratio)
            print(f"颜色掩膜保持原始比例 {ratio:.2f}:1")
        else:
            target_width = int(target_height * 3.5)
            print(f"颜色掩膜使用标准比例 3.5:1 (原始比例 {ratio:.2f}:1 超出合理范围)")
        dst = np.array([[0, 0], [target_width - 1, 0],
                        [target_width - 1, target_height - 1], [0, target_height - 1]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
        warped = cv2.warpPerspective(bgr, M, (target_width, target_height))
        if warped is None or warped.size == 0:
            return None
        return cv2.convertScaleAbs(warped, alpha=1.1, beta=5)
    except Exception:
        return None


def enhanced_plate_rectification(plate_roi, target_height=240):
    """
    增强的车牌矫正函数：基于MTCNN定位结果进行精确轮廓检测和仿射变换矫正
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

        # 1. 灰度化
        gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
        print("灰度化完成")

        # 2. 高斯模糊去噪
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 3. 自适应阈值二值化
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 11, 2)

        # 4. 形态学操作，连接断裂的轮廓
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # 5. 边缘检测
        edges = cv2.Canny(binary, 50, 150)

        # 6. 查找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print("未找到轮廓，使用简单缩放作为备选方案，保持原始比例")
            # 如果找不到轮廓，直接进行简单缩放，保持原始比例
            aspect_ratio = w / h
            target_width = int(target_height * aspect_ratio)
            resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
            enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
            print(f"简单缩放完成，输出尺寸: {enhanced.shape}")
            return enhanced

        print(f"找到 {len(contours)} 个轮廓")

        # 7. 筛选符合车牌特征的轮廓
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
            print("未找到符合车牌形状的轮廓，使用简单缩放作为备选方案，保持原始比例")
            # 如果找不到合适的轮廓，直接进行简单缩放，保持原始比例
            aspect_ratio = w / h
            target_width = int(target_height * aspect_ratio)
            resized = cv2.resize(plate_roi, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
            enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
            print(f"简单缩放完成，输出尺寸: {enhanced.shape}")
            return enhanced

        # 8. 选择最大的候选轮廓
        best_contour = max(plate_contours, key=cv2.contourArea)
        print(f"选择最佳轮廓，面积: {cv2.contourArea(best_contour)}")

        # 9. 多边形逼近，获取四个角点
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

        # 10. 计算目标尺寸（保持合理的车牌比例，但不超过标准范围）
        # 如果原始比例在合理范围内，保持原始比例；否则使用标准比例
        aspect_ratio = w / h
        if 2.5 <= aspect_ratio <= 4.5:
            target_width = int(target_height * aspect_ratio)
            print(f"保持原始比例 {aspect_ratio:.2f}:1")
        else:
            target_width = int(target_height * 3.5)
            print(f"使用标准比例 3.5:1 (原始比例 {aspect_ratio:.2f}:1 超出合理范围)")

        # 目标矩形的四个角点（确保完全方正，添加边距）
        margin = 5  # 添加5像素边距，确保完全方正
        dst_points = np.array([
            [margin, margin],
            [target_width - 1 - margin, margin],
            [target_width - 1 - margin, target_height - 1 - margin],
            [margin, target_height - 1 - margin]
        ], dtype="float32")

        print(f"源角点: {corners}")
        print(f"目标角点: {dst_points}")

        # 11. 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst_points)

        # 12. 执行透视变换
        warped = cv2.warpPerspective(plate_roi, M, (target_width, target_height))

        # 13. 额外的方正化处理：确保四个角完全方正
        if warped is not None and warped.shape[0] > 0 and warped.shape[1] > 0:
            print("开始额外的方正化处理...")

            # 转换为灰度图进行边缘检测
            gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

            # 使用更精确的边缘检测
            edges_warped = cv2.Canny(gray_warped, 30, 100)

            # 查找轮廓
            contours_warped, _ = cv2.findContours(edges_warped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours_warped:
                # 选择最大的轮廓
                largest_contour = max(contours_warped, key=cv2.contourArea)

                # 获取边界矩形
                x, y, w, h = cv2.boundingRect(largest_contour)

                print(f"检测到边界矩形: x={x}, y={y}, w={w}, h={h}")

                # 如果边界矩形与目标尺寸差异较大，进行精确裁剪
                if w > target_width * 0.7 and h > target_height * 0.7:
                    print(f"进行精确裁剪: 边界矩形({w}x{h}) vs 目标尺寸({target_width}x{target_height})")
                    # 裁剪到边界矩形
                    cropped = warped[y:y+h, x:x+w]
                    # 重新调整到标准尺寸，使用双线性插值确保平滑
                    warped = cv2.resize(cropped, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
                    print(f"精确裁剪和调整完成，尺寸: {warped.shape}")

            # 14. 移除过度的几何校正，避免导致车牌变歪
            print("跳过过度的几何校正，保持透视变换的原始效果")

            # 15. 最终的质量检查和微调
            print("进行最终质量检查...")

            # 确保图像尺寸正确
            if warped.shape[:2] != (target_height, target_width):
                warped = cv2.resize(warped, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
                print(f"最终尺寸调整: {warped.shape}")

            print("额外的方正化处理完成")

        # 16. 检查变换结果
        if warped is not None and warped.shape[0] > 0 and warped.shape[1] > 0:
            # 轻微增强对比度
            enhanced = cv2.convertScaleAbs(warped, alpha=1.1, beta=5)
            print(f"增强车牌矫正完成，输出尺寸: {enhanced.shape}")
            return enhanced
        else:
            print("透视变换失败")
            return None

    except Exception as e:
        print(f"增强车牌矫正失败: {e}")
        return None


def recognize_plate_with_box(image_path):
    """返回 (plate_img_path, plate_text, plate_box, plate_color)。

    变更：在识别前对每个候选框的车牌先做透视矫正，再送入 STN+LPRNet，
    并将展示图片替换为矫正后的车牌图。
    """
    try:
        print(f"MTCNN算法开始处理: {image_path}")
        system = _get_system()
        print("MTCNN系统初始化成功")
        # 1) 读取图像（兼容中文路径）
        try:
            data = np.fromfile(image_path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            img = cv2.imread(image_path)
        if img is None:
            print("图像读取失败")
            return None, "检测失败: 无法读取图像", None, ""

        # 2) 使用 MTCNN 定位车牌
        bboxes = system.create_mtcnn_net(
            img, (50, 15), system.device,
            p_model_path=os.path.join(system.repo_root, 'MTCNN/weights/pnet_Weights'),
            o_model_path=os.path.join(system.repo_root, 'MTCNN/weights/onet_Weights')
        )
        if bboxes is None or getattr(bboxes, 'shape', [0])[0] == 0:
            print("MTCNN未检测到车牌")
            return None, "未检测到车牌", None, ""

        results = []
        for i in range(bboxes.shape[0]):
            x1, y1, x2, y2 = [int(v) for v in bboxes[i, :4]]
            x1 = max(0, x1); y1 = max(0, y1); x2 = min(img.shape[1]-1, x2); y2 = min(img.shape[0]-1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            # 原始ROI
            roi = img[y1:y2+1, x1:x2+1, :]
            # 使用增强的车牌矫正函数
            corrected_roi = enhanced_plate_rectification(roi, target_height=240)
            # 若矫正失败则回退原ROI；展示图优先用矫正图
            use_roi = corrected_roi if (isinstance(corrected_roi, np.ndarray) and corrected_roi.size) else roi

            # 按 LPRNet 输入尺寸进行归一化
            im = cv2.resize(use_roi, (94, 24), interpolation=cv2.INTER_CUBIC)
            im = (np.transpose(np.float32(im), (2, 0, 1)) - 127.5) * 0.0078125
            import torch as _torch
            data_t = _torch.from_numpy(im).float().unsqueeze(0).to(system.device)
            transfer = system.stn(data_t)
            preds = system.lprnet(transfer)
            preds = preds.cpu().detach().numpy()
            from LPRNet_Test import decode as _decode, CHARS as _CHARS  # type: ignore
            labels, _ = _decode(preds, _CHARS)
            text = labels[0] if labels else ''
            # 清理车牌文字，去掉不需要的字符
            cleaned_text = _clean_plate_text(text)

            # 保存矫正图以便最佳结果输出
            results.append({
                'box': [x1, y1, x2, y2],
                'label': cleaned_text,
                'score': 1.0,
                'corrected': use_roi
            })

        if not results:
            return None, "未检测到车牌", None, ""
    except Exception as e:
        print(f"MTCNN算法错误: {e}")
        import traceback
        traceback.print_exc()
        return None, f"检测失败: {str(e)}", None, ""

    # 选择一个最佳结果：优先有标签的，其次按得分
    def score_key(r):
        label_ok = 1 if (r.get('label') and len(str(r.get('label'))) >= 3) else 0
        return (label_ok, float(r.get('score') or 0.0))

    best = sorted(results, key=score_key, reverse=True)[0]
    x1, y1, x2, y2 = best['box']

    # 输出矫正后的车牌图片
    corrected_roi = best.get('corrected')
    if corrected_roi is None or getattr(corrected_roi, 'size', 0) == 0:
        # 兜底再次裁剪
        try:
            data = np.fromfile(image_path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            img = cv2.imread(image_path)
        if img is not None:
            # 再尝试一次增强矫正
            fallback = enhanced_plate_rectification(img[y1:y2, x1:x2], target_height=240)
            corrected_roi = fallback if (isinstance(fallback, np.ndarray) and fallback.size) else img[y1:y2, x1:x2]

    if corrected_roi is None:
        try:
            data = np.fromfile(image_path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            img = cv2.imread(image_path)
        if img is None:
            return None, str(best.get('label') or ''), best['box'], ''
        corrected_roi = img[y1:y2, x1:x2]

    # 最终展示图：优先矫正，其次回退到按比例缩放的原ROI
    try:
        data = np.fromfile(image_path, dtype=np.uint8)
        img_full = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        img_full = cv2.imread(image_path)
    if corrected_roi is None or corrected_roi.size == 0:
        fallback_roi = img_full[y1:y2, x1:x2] if img_full is not None else None
        final_roi = resize_plate_image(fallback_roi, target_height=240) if fallback_roi is not None else corrected_roi
    else:
        final_roi = corrected_roi

    tmp_path = write_temporary_image(final_roi, prefix="mtcnn_plate_")
    plate_color = detect_plate_color(final_roi if final_roi is not None else corrected_roi)
    return tmp_path, str(best.get('label') or ''), best['box'], plate_color


def recognize_plate(image_path):
    p, t, _, _ = recognize_plate_with_box(image_path)
    return p, t


    # 注: 角点排序方法已上移复用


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
    """简单的车牌图像缩放和增强（备用方案）"""
    try:
        if bgr is None or bgr.size == 0:
            return bgr

        h, w = bgr.shape[:2]
        print(f"备用缩放方案，原始尺寸: {w}x{h}")

        # 计算目标宽度（保持车牌比例）
        target_width = int(target_height * 3.5)

        # 缩放图像
        resized = cv2.resize(bgr, (target_width, target_height), interpolation=cv2.INTER_CUBIC)

        # 轻微增强
        enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)

        print(f"备用缩放完成，输出尺寸: {enhanced.shape}")
        return enhanced

    except Exception as e:
        print(f"备用缩放失败: {e}")
        return bgr


def rectify_plate_image(bgr, target_height: int = 240):
    """真正的车牌透视矫正：将倾斜的车牌矫正为正面视角

    使用基于轮廓检测的矫正方法（根据提供的图片思路）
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

        # 使用颜色引导+轮廓的透视矫正算法
        corrected = contour_based_plate_correction(bgr, target_height)

        if corrected is not None:
            print("透视矫正成功")
            return corrected
        else:
            print("透视矫正失败，使用带状中心裁剪兜底")
            # 中心带状裁剪，保留高度的60%，尽量剔除上下背景
            ch = int(bgr.shape[0] * 0.6)
            y0 = max(0, (bgr.shape[0] - ch) // 2)
            band = bgr[y0:y0+ch, :]
            return resize_plate_image(band, target_height)

    except Exception as e:
        print(f"车牌矫正失败: {e}")
        # 异常时也采用中心带状兜底
        try:
            ch = int(max(1, bgr.shape[0] * 0.6))
            y0 = max(0, (bgr.shape[0] - ch) // 2)
            band = bgr[y0:y0+ch, :]
            return resize_plate_image(band, target_height)
        except Exception:
            return resize_plate_image(bgr, target_height)
