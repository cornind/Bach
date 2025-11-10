from itertools import permutations
from itertools import groupby
from madmom.audio.chroma import DeepChromaProcessor

from tqdm import tqdm

import librosa
import numpy as np
import scipy.signal
from scipy.stats import pearsonr

from manim import *

from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks_cwt
from scipy.ndimage import maximum_filter1d, minimum_filter1d

Audio_path = "Sviatoslav Richter - The Well-Tempered Clavier, Book 1_Prelude and Fugue No. 1 in C major, BWV 846.flac"


def optimize_triangle_vertices(vertices_temp, vertices):
    """
    优化三角形顶点顺序，使与目标三角形的差异最小

    参数:
        vertices_temp: 三元组，当前三角形顶点 (0-11)
        vertices: 三元组，目标三角形顶点 (0-11)

    返回:
        优化后的vertices_temp顺序
    """
    # 生成所有可能的顶点排列（考虑三角形对称性）
    if vertices is None:
        return vertices_temp, 0
    if len(vertices) > len(vertices_temp):
        for j in range(len(vertices_temp), len(vertices)):
            vertices_temp.append(vertices[j])

    if len(vertices) < len(vertices_temp):
        return vertices_temp, None

    possible_orders = list(permutations(vertices_temp[0:len(vertices)]))

    min_distance = float('inf')
    best_order = vertices_temp

    for order in possible_orders:
        # 计算圆形距离（考虑循环特性）
        total_distance = 0
        for i in range(len(vertices)):
            # 计算在圆上的最短距离
            diff = abs(order[i] - vertices[i])
            circular_distance = min(diff, 12 - diff)
            total_distance += circular_distance

        if total_distance < min_distance:
            min_distance = total_distance
            best_order[0:len(vertices)] = order

    return best_order, min_distance


def find_closest_with_index(arr, c):
    """找到数组中最接近c的数字及其索引"""
    arr = np.array(arr)  # 确保是numpy数组
    distances = np.abs(arr - c)
    idx = np.argmin(distances)  # 找到最小距离的索引
    closest_value = arr[idx]
    return closest_value, idx


def compress_continuous_segments(arr):
    """
    将连续递增且差值为1的片段压缩为单个代表数字

    参数:
    arr: 输入数组

    返回:
    压缩后的数组
    """
    if len(arr) <= 1:
        return arr.copy()

    # 计算相邻元素的差值
    diffs = np.diff(arr)

    # 找到差值不等于1的位置（即连续序列的断点）
    break_points = np.where(diffs != 1)[0] + 1

    # 构建保留索引（第一个元素 + 断点）
    keep_indices = np.concatenate(([0], break_points))

    # 根据索引提取元素
    result = np.array(arr[keep_indices[:-1]] / 2 + arr[keep_indices[1:] - 1] / 2, dtype=int)

    return result


def get_note_name(root_index):
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    return notes[root_index]


def precompute_chord_templates():
    # 基础模板定义
    major_triad = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)
    minor_triad = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)
    dim_triad = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
    aug_triad = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
    dom_seventh = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=np.float32)
    maj_seventh = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1], dtype=np.float32)
    min_seventh = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0], dtype=np.float32)
    half_dim_seventh = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
    dim_seventh = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=np.float32)

    # major_triad = np.array([1.0, 0.05, 0.15, 0.08, 0.95, 0.05, 0.12, 0.85, 0.03, 0.08, 0.05, 0.08], dtype=np.float32)
    # minor_triad = np.array([1.0, 0.05, 0.15, 0.92, 0.05, 0.12, 0.08, 0.82, 0.03, 0.08, 0.05, 0.08], dtype=np.float32)
    # dim_triad = np.array([1.0, 0.05, 0.15, 0.88, 0.05, 0.12, 0.78, 0.03, 0.08, 0.05, 0.08, 0.05], dtype=np.float32)
    # aug_triad = np.array([1.0, 0.05, 0.15, 0.08, 0.92, 0.05, 0.12, 0.08, 0.75, 0.08, 0.05, 0.08], dtype=np.float32)
    #
    # dom_seventh = np.array([1.0, 0.05, 0.15, 0.08, 0.92, 0.05, 0.12, 0.82, 0.03, 0.08, 0.68, 0.08], dtype=np.float32)
    # maj_seventh = np.array([1.0, 0.05, 0.15, 0.08, 0.92, 0.05, 0.12, 0.82, 0.03, 0.08, 0.08, 0.65], dtype=np.float32)
    # min_seventh = np.array([1.0, 0.05, 0.15, 0.88, 0.05, 0.12, 0.08, 0.78, 0.03, 0.08, 0.62, 0.08], dtype=np.float32)
    # half_dim_seventh = np.array([1.0, 0.05, 0.15, 0.85, 0.05, 0.12, 0.75, 0.03, 0.08, 0.05, 0.58, 0.08], dtype=np.float32)
    # dim_seventh = np.array([1.0, 0.05, 0.15, 0.82, 0.05, 0.12, 0.72, 0.03, 0.08, 0.55, 0.08, 0.05], dtype=np.float32)

    # 三和弦模板 - 更强调根音和五音
    major_triad = np.array([1.0, 0.01, 0.03, 0.02, 0.85, 0.01, 0.02, 0.90, 0.01, 0.02, 0.01, 0.02], dtype=np.float32)
    minor_triad = np.array([1.0, 0.01, 0.03, 0.88, 0.01, 0.02, 0.02, 0.85, 0.01, 0.02, 0.01, 0.02], dtype=np.float32)
    dim_triad = np.array([1.0, 0.01, 0.03, 0.85, 0.01, 0.02, 0.80, 0.01, 0.02, 0.01, 0.02, 0.01], dtype=np.float32)

    # 七和弦模板 - 特别强化功能性
    dom_seventh = np.array([1.0, 0.01, 0.03, 0.02, 0.88, 0.01, 0.02, 0.85, 0.01, 0.02, 0.75, 0.02], dtype=np.float32)
    maj_seventh = np.array([1.0, 0.01, 0.03, 0.02, 0.85, 0.01, 0.02, 0.82, 0.01, 0.02, 0.02, 0.70], dtype=np.float32)
    min_seventh = np.array([1.0, 0.01, 0.03, 0.85, 0.01, 0.02, 0.02, 0.80, 0.01, 0.02, 0.70, 0.02], dtype=np.float32)
    half_dim_seventh = np.array([1.0, 0.01, 0.03, 0.82, 0.01, 0.02, 0.78, 0.01, 0.02, 0.01, 0.65, 0.02],
                                dtype=np.float32)
    dim_seventh = np.array([1.0, 0.01, 0.03, 0.80, 0.01, 0.02, 0.75, 0.01, 0.02, 0.68, 0.02, 0.01], dtype=np.float32)

    # # 新增：巴赫音乐中常见的特定和弦
    # # 那不勒斯六和弦 (降二级)
    # neapolitan = np.array([1.0, 0.02, 0.05, 0.85, 0.02, 0.78, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float32)
    #
    # # 法国增六和弦
    # french_sixth = np.array([0.02, 0.85, 0.02, 0.02, 0.02, 0.78, 0.02, 0.02, 0.85, 0.02, 0.02, 0.02], dtype=np.float32)
    templates = []
    Weights_chord = []

    # 三和弦权重
    triad_weight = 1.0
    # 七和弦权重（巴赫中较常见）
    seventh_weight = 1
    # 减七和弦权重（巴赫常用）
    dim_weight = 1

    # 大三和弦 (12个)
    for root in range(12):
        templates.append(np.roll(major_triad, root))
        Weights_chord.append(triad_weight)

    # 小三和弦 (12个)
    for root in range(12):
        templates.append(np.roll(minor_triad, root))
        Weights_chord.append(triad_weight)

    # 减三和弦 (12个)
    for root in range(12):
        templates.append(np.roll(dim_triad, root))
        Weights_chord.append(dim_weight)

    # 增三和弦 (4个唯一的)
    for root in [0, 3, 6, 9]:  # C, D#, F#, A
        templates.append(np.roll(aug_triad, root))
        Weights_chord.append(triad_weight)

    # 属七和弦 (12个) - 提高权重
    for root in range(12):
        templates.append(np.roll(dom_seventh, root))
        Weights_chord.append(seventh_weight)

    # 大七和弦 (12个)
    for root in range(12):
        templates.append(np.roll(maj_seventh, root))
        Weights_chord.append(seventh_weight)

    # 小七和弦 (12个)
    for root in range(12):
        templates.append(np.roll(min_seventh, root))
        Weights_chord.append(seventh_weight)

    # 半减七和弦 (12个)
    for root in range(12):
        templates.append(np.roll(half_dim_seventh, root))
        Weights_chord.append(seventh_weight)

    # 减七和弦 (3个唯一的)
    for root in [0, 4, 8]:  # C, D#, F#
        templates.append(np.roll(dim_seventh, root))
        Weights_chord.append(dim_weight)

    return np.array(templates), np.array(Weights_chord)


# 预计算模板矩阵（全局变量，只计算一次）
CHORD_TEMPLATES, WEIGHT = precompute_chord_templates()


def detect_chord_fast(chroma_avg):
    """优化版的和弦检测函数"""
    # 向量化计算所有相关系数
    chroma_avg_norm = chroma_avg - np.mean(chroma_avg)
    chroma_std = np.std(chroma_avg)

    templates_norm = CHORD_TEMPLATES - np.mean(CHORD_TEMPLATES, axis=1, keepdims=True)
    templates_std = np.std(CHORD_TEMPLATES, axis=1, keepdims=True)

    # 批量计算相关系数
    corr = np.sum(templates_norm * chroma_avg_norm, axis=1) / (templates_std.flatten() * chroma_std * 12)
    corr = corr
    return corr


def detect_inversion(chroma_avg, chord_indices):
    """检测和弦转位"""
    if len(chord_indices) < 3:
        return 0  # 原位

    # 计算每个音级的强度
    note_strengths = [chroma_avg[i] for i in chord_indices]

    # 找到最强的音（可能是根音或转位的低音）
    strongest_idx = np.argmax(note_strengths)
    strongest_note = chord_indices[strongest_idx]

    # 简单的转位检测逻辑
    root_note = chord_indices[0]  # 假设第一个是根音

    # 如果最强音不是根音，可能是转位
    if strongest_note != root_note:
        # 计算与根音的距离
        distance = (strongest_note - root_note) % 12
        if distance == 4:  # 三音在底部，第一转位
            return 1
        elif distance == 7:  # 五音在底部，第二转位
            return 2
        elif distance == 10:  # 七音在底部，第三转位
            return 3

    return 0


def get_chord_affinity_matrix(keys):
    n = len(keys)
    affinity_matrix = np.zeros((n, n))

    note_to_num = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
                   'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}

    # 定义和弦类型之间的亲和力权重（基于C大调和声理论，适用于BWV846）
    type_affinity = {
        ('major', 'major'): 0.9,  # 大三和弦之间，如I-IV-V
        ('major', 'dominant_7th'): 0.8,  # V7到I
        ('major', 'minor'): 0.6,  # I到vi等
        ('major', 'diminished'): 0.4,  # 导音到V
        ('minor', 'minor'): 0.9,
        ('minor', 'major'): 0.6,
        ('minor', 'half_diminished_7th'): 0.7,  # ii7到V
        ('diminished', 'major'): 0.5,
        ('diminished', 'dominant_7th'): 0.6,
        ('augmented', 'augmented'): 0.8,  # 增和弦较少使用
        ('dominant_7th', 'major'): 0.8,
        ('dominant_7th', 'minor'): 0.7,
        ('dominant_7th', 'diminished'): 0.6,
        ('major_7th', 'major_7th'): 0.9,
        ('major_7th', 'dominant_7th'): 0.7,
        ('minor_7th', 'minor_7th'): 0.9,
        ('minor_7th', 'dominant_7th'): 0.8,
        ('half_diminished_7th', 'half_diminished_7th'): 0.9,
        ('half_diminished_7th', 'dominant_7th'): 0.7,
        ('diminished_7th', 'diminished_7th'): 0.8,
        # 默认其他组合
    }

    for i in range(n):
        for j in range(n):
            if i == j:
                affinity_matrix[i][j] = 1.0
                continue

            chord1 = keys[i]
            chord2 = keys[j]

            try:
                parts1 = chord1.split(' ')
                parts2 = chord2.split(' ')
                if len(parts1) == 2:
                    root1, type1 = parts1
                else:
                    root1 = parts1[0]
                    type1 = ' '.join(parts1[1:])
                if len(parts2) == 2:
                    root2, type2 = parts2
                else:
                    root2 = parts2[0]
                    type2 = ' '.join(parts2[1:])
            except:
                affinity_matrix[i][j] = 0.2
                continue

            root_num1 = note_to_num[root1]
            root_num2 = note_to_num[root2]
            root_distance = min(abs(root_num1 - root_num2), 12 - abs(root_num1 - root_num2))

            # 根音亲和力
            if root_distance == 0:
                root_aff = 0.4
            elif root_distance == 5 or root_distance == 7:
                root_aff = 0.5  # IV-I, V-I
            elif root_distance == 3 or root_distance == 4:
                root_aff = 0.3
            elif root_distance == 2 or root_distance == 10:
                root_aff = 0.2
            else:
                root_aff = 0.1

            # 类型亲和力
            type_aff = type_affinity.get((type1, type2), 0.4)
            type_aff = max(type_aff, type_affinity.get((type2, type1), 0.4))  # 确保对称

            # 总亲和力：根音和类型的组合
            affinity = root_aff * type_aff
            affinity_matrix[i][j] = min(max(affinity, 0), 1)

    return affinity_matrix


def detect_key_over_time_beats(audio_path, sr=22050):
    """
    基于节拍分段检测音频文件的调性。
    返回列表：每个元素为 (start_time, end_time, key_name)
    beats_per_segment: 每段包含的拍子数（可调，4表示约一个小节）
    """
    # 修改chords列表，只保留4个唯一的增三和弦
    keys = [
        # 大三和弦 (12个)
        "C major", "C# major", "D major", "D# major", "E major", "F major",
        "F# major", "G major", "G# major", "A major", "A# major", "B major",
        # 小三和弦 (12个)
        "C minor", "C# minor", "D minor", "D# minor", "E minor", "F minor",
        "F# minor", "G minor", "G# minor", "A minor", "A# minor", "B minor",
        # 减三和弦 (12个)
        "C diminished", "C# diminished", "D diminished", "D# diminished", "E diminished", "F diminished",
        "F# diminished", "G diminished", "G# diminished", "A diminished", "A# diminished", "B diminished",
        # 增三和弦 (只保留4个唯一的)
        "C augmented", "C# augmented", "D augmented", "D# augmented",
        # 属七和弦 (12个)
        "C dominant_7th", "C# dominant_7th", "D dominant_7th", "D# dominant_7th", "E dominant_7th", "F dominant_7th",
        "F# dominant_7th", "G dominant_7th", "G# dominant_7th", "A dominant_7th", "A# dominant_7th", "B dominant_7th",
        # 大七和弦 (12个)
        "C major_7th", "C# major_7th", "D major_7th", "D# major_7th", "E major_7th", "F major_7th",
        "F# major_7th", "G major_7th", "G# major_7th", "A major_7th", "A# major_7th", "B major_7th",
        # 小七和弦 (12个)
        "C minor_7th", "C# minor_7th", "D minor_7th", "D# minor_7th", "E minor_7th", "F minor_7th",
        "F# minor_7th", "G minor_7th", "G# minor_7th", "A minor_7th", "A# minor_7th", "B minor_7th",
        # 半减七和弦 (12个)
        "C half_diminished_7th", "C# half_diminished_7th", "D half_diminished_7th", "D# half_diminished_7th",
        "E half_diminished_7th", "F half_diminished_7th",
        "F# half_diminished_7th", "G half_diminished_7th", "G# half_diminished_7th", "A half_diminished_7th",
        "A# half_diminished_7th", "B half_diminished_7th",
        # 减七和弦 (只保留3个唯一的)
        "C diminished_7th", "C# diminished_7th", "D diminished_7th"
    ]
    Affinity = get_chord_affinity_matrix(keys)
    # y, sr = librosa.load(audio_path, sr=sr, duration=None)
    # y = librosa.effects.harmonic(y, margin=8)
    # total_duration = len(y) / sr
    #
    # chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    # chroma = librosa.feature.chroma_cens(y=y, sr=sr, fmin = librosa.note_to_hz("C2"), n_octaves = 3)
    # chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=4096)

    dcp = DeepChromaProcessor()
    chroma = dcp(Audio_path).T
    # chroma[chroma < 0.5] = 0
    total_duration = np.size(chroma, 1) / 10

    segments = []
    corr_seg = []
    out_try1 = np.linspace(0, total_duration, int(total_duration / 0.1))
    src = np.size(chroma, 1) / total_duration

    total_iterations = len(out_try1[:-1])

    # 创建tqdm实例
    with tqdm(total=total_iterations, desc="Initial", position=0) as pbar:
        for i, num in enumerate(out_try1[:-1]):
            start = max(0, num - 0.2)
            end = min(total_duration, num + 0.3)

            start_sample = int(start * src)
            end_sample = int(end * src)

            chroma_avg = np.mean(chroma[:, start_sample:end_sample], axis=1)

            corr_set = detect_chord_fast(chroma_avg) * WEIGHT

            ind_max = np.argmax(corr_set)
            start_local = out_try1[i]
            end_local = out_try1[i + 1]
            segments.append((start_local, end_local, keys[ind_max]))
            corr_seg.append(corr_set)

            # 更新进度条描述
            pbar.set_description(f"Segment {i}: {start_local:.2f}s to {end_local:.2f}s")
            # 更新进度条（每次迭代一次）
            pbar.update(1)

    corr_seg = np.array(corr_seg)
    corr_diff = corr_seg[1:, :] - corr_seg[:-1, :]

    # 处理数据（保持原有逻辑）
    corr_seg_max = np.max(corr_seg, axis=1)
    sorted_indices = np.argsort(-corr_seg, axis=1)
    binary_matrix = np.zeros_like(corr_diff, dtype=int)

    N_order = 10
    # 将前N列的位置设置为1
    for i in range(corr_diff.shape[0]):
        binary_matrix[i, sorted_indices[i, :N_order]] = 1

    corr_diff_sum = np.sum(abs(corr_diff) * binary_matrix, axis=1)

    smoothed_signal = corr_diff_sum
    # smoothed_signal =median_filter(smoothed_signal, 10)
    # smoothed_signal = minimum_filter1d(smoothed_signal, 10)
    smoothed_signal = gaussian_filter1d(smoothed_signal, 5, radius=25)
    # smoothed_signal = gaussian_filter1d(smoothed_signal, 20, radius=20)
    # peaks = find_peaks_cwt(smoothed_signal, 8, min_snr=0.6, noise_perc=10)

    peaks = scipy.signal.argrelextrema(smoothed_signal, np.greater_equal, order=5)
    peaks = peaks[0]

    peaks = compress_continuous_segments(peaks)

    peaks = peaks[peaks > 0]

    for i, row in enumerate(corr_seg.transpose()):
        if 20 < i < 60:
            continue
        plt.plot(row, label=f'{keys[i]}', marker='o')

        if i > 75:
            break

    for peak in peaks:
        plt.axvline(x=peak, color='red', linestyle='--', linewidth=2)

    plt.legend()
    plt.show()
    plt.plot(smoothed_signal, marker='o')
    plt.plot(peaks, smoothed_signal[peaks], 'ro', markersize=8)

    plt.grid(True, alpha=0.3)
    plt.show(block=True)
    plt.pause(0.5)
    # 处理分段数据
    reference_corr = np.average(corr_seg, axis=0)
    segments_store = segments.copy()
    segments = []

    peaks = np.insert(peaks, 0, 0)
    peaks = np.append(peaks, len(segments_store) - 1)

    prev_segment_chord_idx = None
    corr_avg_pre = None
    for index, peak in enumerate(peaks[:-1]):
        start = segments_store[peak][0]
        if index < len(peaks) - 1:
            end = segments_store[peaks[index + 1]][0]
        else:
            end = segments_store[peaks[index]][1]

        segment_length = peaks[index + 1] - peak
        weights = np.hanning(segment_length)
        window = np.linspace(1, 0, segment_length)
        # weights = weights * (window+1)

        weighted_segment = corr_seg[peak:peaks[index + 1], :] * weights[:, np.newaxis]
        if corr_avg_pre is not None:
            corr_avg = np.linalg.norm(weighted_segment, axis=0, ord=2)
            corr_avg_pre_temp = corr_avg_pre

            corr_avg_pre = corr_avg
            corr_avg = (corr_avg - corr_avg_pre_temp) * np.sqrt(corr_avg)
        else:
            corr_avg = np.linalg.norm(weighted_segment, axis=0, ord=2)
            corr_avg_pre = corr_avg

        # 应用亲和力到最终选择
        if prev_segment_chord_idx is not None:
            transition_weights = Affinity[prev_segment_chord_idx, :]
            final_choice = 0.8 * corr_avg + 0.4 * transition_weights
        else:
            final_choice = corr_avg

        ind_max = np.argmax(final_choice)
        prev_segment_chord_idx = ind_max

        segments.append((start, end, keys[ind_max]))

    # 合并相同调性的连续段
    segments_store = segments.copy()
    segments = []
    index = 0
    while index < len(segments_store):
        start, end, key = segments_store[index]
        # 合并连续相同调性的段
        next_index = index + 1
        while (next_index < len(segments_store) and
               segments_store[next_index][2] == key):
            end = segments_store[next_index][1]
            next_index += 1
        segments.append((start, end, key))
        index = next_index

    # segments = post_process_chords(segments)
    for segment in segments:
        print(segment)
    return segments


class BaroqueStyleBackground(VGroup):
    """巴洛克风格的背景装饰"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # 创建巴洛克风格的装饰边框
        border_width = 0.1
        border_rect = Rectangle(
            width=config.frame_width - border_width,
            height=config.frame_height - border_width,
            stroke_width=8,
            stroke_color=GOLD_D,
            fill_opacity=0
        )
        self.add(border_rect)


class MusicalNoteParticles(VGroup):
    """音乐音符粒子效果"""

    def __init__(self, num_notes=20, **kwargs):
        super().__init__(**kwargs)

        # 音符符号
        note_symbols = ["♪", "♫"]
        gold_colors = [GOLD_A, GOLD_B, GOLD_C, GOLD_D, GOLD_E]
        notes = VGroup()
        for _ in range(num_notes):
            note = Text(
                str(np.random.choice(note_symbols)),
                font_size=np.random.uniform(12, 24),
                color=np.random.choice(gold_colors),
                fill_opacity=0.2,
                font="Arial"
            )
            note.move_to([
                np.random.uniform(-6, 6),
                np.random.uniform(-3, 3),
                0
            ])
            self.add(note)


class BachSignature(VGroup):
    """巴赫签名装饰"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # 巴赫签名文字
        signature = Text("J.S. Bach", font="Times New Roman", font_size=20, color=GOLD_A)
        bach_dates = Text("1685-1750", font="Times New Roman", font_size=12, color=GOLD_C)

        bach_dates.next_to(signature, DOWN, buff=0.1)
        self.add(signature, bach_dates)


class BachTonalityTessellation(Scene):
    def construct(self):
        global Audio_path

        # config.frame_width = self.camera.get_frame_width()
        # config.frame_height = self.camera.get_frame_height()

        audio_path = Audio_path[:]

        # 设置更丰富的古典风格背景
        self.camera.background_color = "#0f0f1f"  # 更深的蓝色背景

        # 添加巴洛克风格背景装饰
        baroque_bg = BaroqueStyleBackground()
        self.add(baroque_bg)

        # 添加浮动音符粒子 - 修复了num_30错误
        note_particles = MusicalNoteParticles(num_notes=18)
        note_particles.set_opacity(0.1)
        self.add(note_particles)

        # 添加巴赫签名装饰
        bach_signature = BachSignature()
        bach_signature.to_corner(DL, buff=0.3)  # 改为左下角
        self.add(bach_signature)

        # 定义十二平均律的12个音符（圆上的点）
        notes = ["C", "C#/Db", "D", "D#/Eb", "E", "F", "F#/Gb", "G", "G#/Ab", "A", "A#/Bb", "B"]
        radius = 2.4  # 稍大一些的圆半径

        # 创建更华丽的音轮 - 使用多层圆环
        outer_circle = Circle(radius=radius + 0.3, color=GOLD_D, stroke_width=2, fill_opacity=0)
        middle_circle = Circle(radius=radius + 0.15, color=GOLD_C, stroke_width=1, fill_opacity=0)
        main_circle = Circle(radius=radius, color=GOLD_A, stroke_width=4)

        # 添加装饰性的内圆
        inner_circle = Circle(radius=radius * 0.7, color=GOLD_B, stroke_width=2, fill_opacity=0.05)
        innermost_circle = Circle(radius=radius * 0.3, color=GOLD_C, stroke_width=1, fill_opacity=0.1)

        circle_group = VGroup(outer_circle, middle_circle, main_circle
                              # , inner_circle, innermost_circle
                              )
        self.add(circle_group)

        # 创建装饰性的辐射线
        # for i in range(12):
        #     angle = i * PI / 6
        #     start_point = (radius * 0.3) * np.array([np.cos(angle), np.sin(angle), 0])
        #     end_point = (radius + 0.25) * np.array([np.cos(angle), np.sin(angle), 0])
        #     ray = Line(start_point, end_point, color=GOLD_E, stroke_width=1, stroke_opacity=0.3)
        #     self.add(ray)

        # 创建12个点和标签 - 使用更古典的样式
        points = []
        labels = []
        angle_step = 2 * PI / 12

        for i, note in enumerate(notes):
            angle = i * angle_step
            point = radius * np.array([np.cos(angle), np.sin(angle), 0])

            # 创建更精美的点
            dot_outer = Circle(radius=0.12, color=GOLD_D, fill_opacity=0.8, stroke_width=2)
            dot_inner = Circle(radius=0.06, color=WHITE, fill_opacity=1)
            dot_group = VGroup(dot_outer, dot_inner).move_to(point)

            # 使用更优雅的字体和颜色
            label = Text(note, font_size=22, font="Times New Roman",
                         color=GOLD_A, weight=BOLD).next_to(point * 1.2, OUT, buff=0.15)

            points.append(dot_group)
            labels.append(label)
            self.add(dot_group, label)

        # 添加中心装饰 - 巴赫花体字

        center_dot = Dot(ORIGIN, color=GOLD_D, radius=0.08)
        center_group = VGroup(center_dot)
        self.add(center_group)

        # 完整的调性字典
        tonalities = {
            # 大三和弦 (Major Triads)
            "C major": [0, 4, 7], "C# major": [1, 5, 8], "D major": [2, 6, 9],
            "D# major": [3, 7, 10], "E major": [4, 8, 11], "F major": [5, 9, 0],
            "F# major": [6, 10, 1], "G major": [7, 11, 2], "G# major": [8, 0, 3],
            "A major": [9, 1, 4], "A# major": [10, 2, 5], "B major": [11, 3, 6],

            # 小三和弦 (Minor Triads)
            "C minor": [0, 3, 7], "C# minor": [1, 4, 8], "D minor": [2, 5, 9],
            "D# minor": [3, 6, 10], "E minor": [4, 7, 11], "F minor": [5, 8, 0],
            "F# minor": [6, 9, 1], "G minor": [7, 10, 2], "G# minor": [8, 11, 3],
            "A minor": [9, 0, 4], "A# minor": [10, 1, 5], "B minor": [11, 2, 6],

            # 减三和弦 (Diminished Triads)
            "C diminished": [0, 3, 6], "C# diminished": [1, 4, 7], "D diminished": [2, 5, 8],
            "D# diminished": [3, 6, 9], "E diminished": [4, 7, 10], "F diminished": [5, 8, 11],
            "F# diminished": [6, 9, 0], "G diminished": [7, 10, 1], "G# diminished": [8, 11, 2],
            "A diminished": [9, 0, 3], "A# diminished": [10, 1, 4], "B diminished": [11, 2, 5],

            # 增三和弦 (Augmented Triads)
            "C augmented": [0, 4, 8], "C# augmented": [1, 5, 9], "D augmented": [2, 6, 10],
            "D# augmented": [3, 7, 11], "E augmented": [4, 8, 0], "F augmented": [5, 9, 1],
            "F# augmented": [6, 10, 2], "G augmented": [7, 11, 3], "G# augmented": [8, 0, 4],
            "A augmented": [9, 1, 5], "A# augmented": [10, 2, 6], "B augmented": [11, 3, 7],

            # 属七和弦 (Dominant 7th)
            "C dominant_7th": [0, 4, 7, 10], "C# dominant_7th": [1, 5, 8, 11], "D dominant_7th": [2, 6, 9, 0],
            "D# dominant_7th": [3, 7, 10, 1], "E dominant_7th": [4, 8, 11, 2], "F dominant_7th": [5, 9, 0, 3],
            "F# dominant_7th": [6, 10, 1, 4], "G dominant_7th": [7, 11, 2, 5], "G# dominant_7th": [8, 0, 3, 6],
            "A dominant_7th": [9, 1, 4, 7], "A# dominant_7th": [10, 2, 5, 8], "B dominant_7th": [11, 3, 6, 9],

            # 大七和弦 (Major 7th)
            "C major_7th": [0, 4, 7, 11], "C# major_7th": [1, 5, 8, 0], "D major_7th": [2, 6, 9, 1],
            "D# major_7th": [3, 7, 10, 2], "E major_7th": [4, 8, 11, 3], "F major_7th": [5, 9, 0, 4],
            "F# major_7th": [6, 10, 1, 5], "G major_7th": [7, 11, 2, 6], "G# major_7th": [8, 0, 3, 7],
            "A major_7th": [9, 1, 4, 8], "A# major_7th": [10, 2, 5, 9], "B major_7th": [11, 3, 6, 10],

            # 小七和弦 (Minor 7th)
            "C minor_7th": [0, 3, 7, 10], "C# minor_7th": [1, 4, 8, 11], "D minor_7th": [2, 5, 9, 0],
            "D# minor_7th": [3, 6, 10, 1], "E minor_7th": [4, 7, 11, 2], "F minor_7th": [5, 8, 0, 3],
            "F# minor_7th": [6, 9, 1, 4], "G minor_7th": [7, 10, 2, 5], "G# minor_7th": [8, 11, 3, 6],
            "A minor_7th": [9, 0, 4, 7], "A# minor_7th": [10, 1, 5, 8], "B minor_7th": [11, 2, 6, 9],

            # 半减七和弦 (Half-Diminished 7th)
            "C half_diminished_7th": [0, 3, 6, 10], "C# half_diminished_7th": [1, 4, 7, 11],
            "D half_diminished_7th": [2, 5, 8, 0],
            "D# half_diminished_7th": [3, 6, 9, 1], "E half_diminished_7th": [4, 7, 10, 2],
            "F half_diminished_7th": [5, 8, 11, 3],
            "F# half_diminished_7th": [6, 9, 0, 4], "G half_diminished_7th": [7, 10, 1, 5],
            "G# half_diminished_7th": [8, 11, 2, 6],
            "A half_diminished_7th": [9, 0, 3, 7], "A# half_diminished_7th": [10, 1, 4, 8],
            "B half_diminished_7th": [11, 2, 5, 9],

            # 减七和弦 (Diminished 7th)
            "C diminished_7th": [0, 3, 6, 9], "C# diminished_7th": [1, 4, 7, 10], "D diminished_7th": [2, 5, 8, 11],
            "D# diminished_7th": [3, 6, 9, 0], "E diminished_7th": [4, 7, 10, 1], "F diminished_7th": [5, 8, 11, 2],
            "F# diminished_7th": [6, 9, 0, 3], "G diminished_7th": [7, 10, 1, 4], "G# diminished_7th": [8, 11, 2, 5],
            "A diminished_7th": [9, 0, 3, 6], "A# diminished_7th": [10, 1, 4, 7], "B diminished_7th": [11, 2, 5, 8],

            # 挂留和弦 (Suspended Chords)
            "C sus2": [0, 2, 7], "C# sus2": [1, 3, 8], "D sus2": [2, 4, 9],
            "D# sus2": [3, 5, 10], "E sus2": [4, 6, 11], "F sus2": [5, 7, 0],
            "F# sus2": [6, 8, 1], "G sus2": [7, 9, 2], "G# sus2": [8, 10, 3],
            "A sus2": [9, 11, 4], "A# sus2": [10, 0, 5], "B sus2": [11, 1, 6],

            "C sus4": [0, 5, 7], "C# sus4": [1, 6, 8], "D sus4": [2, 7, 9],
            "D# sus4": [3, 8, 10], "E sus4": [4, 9, 11], "F sus4": [5, 10, 0],
            "F# sus4": [6, 11, 1], "G sus4": [7, 0, 2], "G# sus4": [8, 1, 3],
            "A sus4": [9, 2, 4], "A# sus4": [10, 3, 5], "B sus4": [11, 4, 6],

            # 增六和弦 (Augmented 6th Chords)
            "Italian 6th": [6, 8, 0],  # 意大利增六和弦
            "French 6th": [6, 8, 10, 0],  # 法国增六和弦
            "German 6th": [6, 8, 10, 1]  # 德国增六和弦
        }

        # 音频分析
        segments = detect_key_over_time_beats(audio_path)

        indices_temp = None

        # 创建更华丽的标题
        title_bg = Rectangle(width=9, height=0.7, fill_color=BLACK,
                             fill_opacity=0.1, stroke_color=GOLD_D, stroke_width=2)
        title_bg.to_edge(UP, buff=0.3)

        name = Audio_path.split('-', 1);
        title = Text(name[0],
                     font_size=20, font="SimSun", color=GOLD_A)
        subtitle = Text(name[1].removesuffix('.flac'),
                        font_size=14, font="Times New Roman", color=GOLD_C)

        title.next_to(title_bg.get_top(), DOWN, buff=0.1)
        subtitle.next_to(title, DOWN, buff=0.05)

        self.add(title_bg, title, subtitle)

        # inner_decoration = Star(n=6, outer_radius=0.3, color=GOLD_E,
        #                         fill_opacity=0.2, stroke_width=2)
        # center_monogram = Text("♪", font_size=6,
        #                        color=GOLD_A, weight=BOLD)
        # inner_decoration = VGroup(inner_decoration, center_monogram)
        # self.add(inner_decoration)

        self.add_sound(audio_path)

        if segments and segments[0][0] > 0:
            self.wait(segments[0][0])

        # 主动画循环
        triangle = None
        label = None
        label_bg_obj = None
        inner_decoration_prev = None
        key_temp = None
        indices_temp = None
        for start, end, key in segments:
            if key in tonalities and key != key_temp:
                indices = tonalities[key]
                indices1 = indices[:]

                # 根据调性类型选择颜色和样式
                if "major" in key:
                    triangle_color = GOLD_A  # 大调用金色
                    fill_opacity = 0.4
                    Heat = 2
                else:
                    triangle_color = "#c0c0c0"  # 小调用银色
                    fill_opacity = 0.3
                    Heat = 1

                if triangle is not None:
                    # if len(indices_temp) > len(indices):
                    #     for _ in range(len(indices),len(indices_temp)):
                    #         indices.append(indices[-1])

                    indices_temp, _ = optimize_triangle_vertices(indices_temp[:], indices)
                    vertices_temp = [points[i].get_center() for i in indices_temp]
                    triangle.become(Polygon(*vertices_temp, color=triangle_color,
                                            fill_opacity=fill_opacity, stroke_width=4))

                vertices = [points[i].get_center() for i in indices]
                # 创建更华丽的三角形
                triangle_now = Polygon(*vertices, color=triangle_color,
                                       fill_opacity=fill_opacity, stroke_width=4)

                # 添加三角形内部的装饰
                triangle_center = np.mean(vertices, axis=0)

                segment_duration = end - start
                ani_time = min(segment_duration / 2.1, 0.4)

                chord_translations = {
                    "major": "大三和弦",
                    "minor": "小三和弦",
                    "diminished": "减三和弦",
                    "augmented": "增三和弦",
                    "dominant_7th": "属七和弦",
                    "major_7th": "大七和弦",
                    "minor_7th": "小七和弦",
                    "half_diminished_7th": "半减七和弦",
                    "diminished_7th": "减七和弦",
                    "sus2": "挂二和弦",
                    "sus4": "挂四和弦",
                    "aug": "增和弦",
                    "dim": "减和弦",
                    "maj7": "大七和弦",
                    "min7": "小七和弦",
                    "dom7": "属七和弦",
                    "hdim7": "半减七和弦",
                    "dim7": "减七和弦"
                }
                # 创建华丽的调性标签
                sorted_items = sorted(chord_translations.items(), key=lambda x: len(x[0]), reverse=True)
                key_display = key
                for eng, chi in sorted_items:
                    key_display = key_display.replace(eng, chi)

                label_bg = RoundedRectangle(corner_radius=0.1, width=2.5, height=0.7,
                                            fill_color=BLACK, fill_opacity=0.1,
                                            stroke_color=triangle_color, stroke_width=2)
                label_bg.to_edge(RIGHT, buff=1)

                label_now = Text(f"{key_display}", font_size=24,
                                 font="SimSun", color=triangle_color)
                label_now.move_to(label_bg.get_center())

                # 更新所有元素的颜色
                for point in points:
                    point.set_color(triangle_color)

                center_group.set_color(triangle_color)
                circle_group.set_color(triangle_color)
                for label_here in labels:
                    label_here.set_color(triangle_color)

                title.set_color(triangle_color)
                subtitle.set_color(triangle_color)
                # inner_decoration.set_color(triangle_color)
                title_bg.set_color(triangle_color)
                note_particles.set_color(triangle_color)
                baroque_bg.set_color(triangle_color)
                bach_signature.set_color(triangle_color)
                # 执行动画序列
                if triangle is not None:

                    if len(indices_temp) > len(indices):
                        ani_time = ani_time * 2
                        # triangle_mid = triangle_now.copy()
                        # triangle_mid.make_smooth()
                        indices_tri1, _ = optimize_triangle_vertices(indices_temp[:len(indices)], indices)
                        vertices_temp = [points[i].get_center() for i in indices_tri1]

                        triangle1 = Polygon(*vertices_temp, color=triangle_color,
                                            fill_opacity=fill_opacity, stroke_width=4)
                        vertex_indices = [indices_temp[0]]  # Always include vertex 0
                        vertex_indices.extend(indices_temp[len(indices) - 1:])  # Add the range

                        triangle2 = Polygon(*[points[i].get_center() for i in vertex_indices],
                                            color=triangle_color,
                                            fill_opacity=fill_opacity, stroke_width=0)
                        triangle.become(triangle1)
                        self.add(triangle2)
                        # triangle.make_smooth()
                        self.play(
                            FadeOut(triangle2),
                            Transform(triangle, triangle_now),
                            Transform(label, label_now),
                            Transform(label_bg_obj, label_bg),
                            # inner_decoration.animate.move_to(triangle_center),
                            run_time=ani_time,
                            *[note_pa.animate.move_to(
                                np.array([
                                    np.random.uniform(-6, 6),
                                    np.random.uniform(-3, 3), 0
                                ]) * (Heat / 3) + note_pa.get_center() * (1 - Heat / 3)
                            ) for note_pa in note_particles],
                            rate_func=smooth
                        )

                    else:

                        self.play(
                            Transform(triangle, triangle_now),
                            Transform(label, label_now),
                            Transform(label_bg_obj, label_bg),
                            # inner_decoration.animate.move_to(triangle_center),
                            run_time=ani_time,
                            *[note_pa.animate.move_to(
                                np.array([
                                    np.random.uniform(-6, 6),
                                    np.random.uniform(-3, 3), 0
                                ]) * (Heat / 3) + note_pa.get_center() * (1 - Heat / 3)
                            ) for note_pa in note_particles],
                            rate_func=smooth
                        )
                else:
                    triangle = triangle_now
                    label = label_now
                    label_bg_obj = label_bg
                    print("Ouch!")
                    self.play(
                        FadeIn(triangle),
                        FadeIn(label),
                        FadeIn(label_bg_obj),
                        # FadeIn(inner_decoration),
                        run_time=ani_time,
                        rate_func=smooth
                    )

                self.wait(segment_duration - ani_time)
                key_temp = key
                indices_temp = indices1[:]
            else:
                key_temp = key
                self.wait(end - start)

        # 最终致谢文字
        final_bg = Rectangle(width=6, height=3, fill_color=GOLD_D,
                             fill_opacity=0.1, stroke_color=GOLD_D, stroke_width=3).move_to(DOWN / 4)

        farewell = Text("Thanks", font_size=36, font="SimSun", color=GOLD_A)
        quote = Text("「音乐是上帝赐给人类最美好的礼物」", font_size=18, font="SimSun", color=GOLD_C)
        bach_quote = Text("- J.S. Bach", font_size=14, font="Times New Roman", color=GOLD_E)

        farewell.move_to(ORIGIN)
        quote.next_to(farewell, DOWN, buff=0.3)
        bach_quote.next_to(quote, DOWN, buff=0.2)

        final_group = VGroup(final_bg, farewell, quote, bach_quote)

        self.play(
            FadeIn(final_bg),
            Write(farewell),
            Write(quote),
            Write(bach_quote),
            FadeOut(Group(*self.get_mobject_family_members())),
            run_time=3
        )
        self.wait(2)


if __name__ == "__main__":
    from manim import config

    config.max_files_cached = 1000
    config.media_embed = True
    config["output_file"] = "bach_onset2"  # 指定保存路径
    config.format = "mp4"  # 直接生成 GIF
    config.quality = "fourk_quality"
    print(config.frame_size)

    # 渲染视频
    scene = BachTonalityTessellation()
    scene.render()
