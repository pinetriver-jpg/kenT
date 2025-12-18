import cv2
import numpy as np
import random
import math

# --- ShapeGenerator と Particle クラスは変更なし ---
class ShapeGenerator:
    @staticmethod
    def get_fox_shape(scale=100, num_points=200):
        points = []
        for _ in range(num_points):
            r = random.random()
            if r < 0.6:
                u = random.uniform(-1, 1)
                v = random.uniform(0.5, 2.0)
                if abs(u) < v * 0.5:
                    points.append((u * scale, -v * scale * 0.8))
            else:
                side = 1 if random.random() < 0.5 else -1
                ux = random.uniform(0.3, 0.8) * side
                uy = random.uniform(1.0, 1.8)
                points.append((ux * scale, -uy * scale))
        return points

    @staticmethod
    def get_heart_shape(scale=10, num_points=200):
        points = []
        for _ in range(num_points):
            t = random.uniform(0, 2 * math.pi)
            x = 16 * math.sin(t)**3
            y = -(13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t))
            r = math.sqrt(random.random())
            points.append((x * scale * r, y * scale * r))
        return points

class Particle:
    def __init__(self, x, y, target_x, target_y, color):
        self.x = x
        self.y = y
        self.target_x = target_x
        self.target_y = target_y
        self.color = color
        self.size = random.randint(2, 5)
        self.vx = 0
        self.vy = 0
        self.is_released = False

    def update(self):
        if not self.is_released:
            self.x += (self.target_x - self.x) * 0.1
            self.y += (self.target_y - self.y) * 0.1
            self.x += random.uniform(-1, 1)
            self.y += random.uniform(-1, 1)
        else:
            self.x += self.vx
            self.y += self.vy
            self.vx *= 0.98
            self.vy *= 0.98

    def repel(self, repel_x, repel_y, force=20):
        dx = self.x - repel_x
        dy = self.y - repel_y
        dist = math.hypot(dx, dy)
        if dist < 150:
            self.is_released = True
            power = (150 - dist) / 10
            self.vx += (dx / dist) * power
            self.vy += (dy / dist) * power

    def draw(self, img):
        if 0 <= self.x < img.shape[1] and 0 <= self.y < img.shape[0]:
            cv2.circle(img, (int(self.x), int(self.y)), self.size, self.color, -1)

# --- ParticleSystem クラスを更新 ---
class ParticleSystem:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.particles = []
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)

    def spawn_shape(self, center_x, center_y, shape_type):
        points = []
        color = (255, 255, 255)
        if shape_type == "FOX":
            points = ShapeGenerator.get_fox_shape(scale=80)
            color = (0, 165, 255)
        elif shape_type == "HEART":
            points = ShapeGenerator.get_heart_shape(scale=8)
            color = (147, 20, 255)
        elif shape_type == "PENCIL":
            points = [(random.uniform(-5, 5), random.uniform(-5, 5)) for _ in range(5)]
            color = (255, 255, 0)

        for px, py in points:
            start_x = center_x + random.uniform(-50, 50)
            start_y = center_y + random.uniform(-50, 50)
            target_absolute_x = center_x + px
            target_absolute_y = center_y + py
            p = Particle(start_x, start_y, target_absolute_x, target_absolute_y, color)
            self.particles.append(p)

    # 引数に hand_positions を追加
    def update_and_draw(self, img_bg, repel_points=[], hand_positions=[]):
        # 軌跡フェードアウト
        self.canvas = cv2.addWeighted(self.canvas, 0.92, np.zeros_like(self.canvas), 0.08, 0)

        # 粒子の更新と描画
        for p in self.particles:
            for rx, ry in repel_points:
                p.repel(rx, ry, force=20)
            p.update()
            p.draw(self.canvas)
        
        self.particles = [p for p in self.particles if not (p.is_released and (p.x < 0 or p.x > self.width))]

        # --- 追加機能：キャンバスへの現在の手の位置表示 ---
        for hx, hy in hand_positions:
            # 光るマーカーのように描画
            # ぼんやりした光
            overlay = self.canvas.copy()
            cv2.circle(overlay, (hx, hy), 20, (200, 200, 255), -1)
            self.canvas = cv2.addWeighted(self.canvas, 0.6, overlay, 0.4, 0)
            # 中心の芯
            cv2.circle(self.canvas, (hx, hy), 8, (255, 255, 255), -1)

        return self.canvas