import cv2
import mediapipe as mp
import math

class HandDetector:
    def __init__(self, max_hands=2):
        self.mp_hands = mp.solutions.hands
        # 信頼度を高めに設定して誤検知を防ぐ
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

    def find_hands(self, img):
        # MediaPipeはRGB画像を必要とする
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        return self.results.multi_hand_landmarks

    def get_hand_data(self, img, hand_landmarks):
        """
        指先の座標と、指が伸びているかのリストを返す
        """
        h, w, c = img.shape
        lm_list = []
        
        # 各関節の座標を取得
        for id, lm in enumerate(hand_landmarks.landmark):
            cx, cy = int(lm.x * w), int(lm.y * h)
            lm_list.append([id, cx, cy])

        # 指が伸びているか判定 (親指, 人差, 中, 薬, 小)
        fingers = []
        if len(lm_list) != 0:
            # 親指 (x座標の比較: 右手左手で判定が変わるため簡易的に先端と関節比較)
            # 注: 本格的な判定には左右判定が必要だが、ここでは簡易実装とする
            thumb_tip_x = lm_list[4][1]
            thumb_ip_x = lm_list[3][1]
            # 簡易的に距離で判定
            fingers.append(1 if abs(thumb_tip_x - thumb_ip_x) > 20 else 0)

            # 他の4本の指 (Y座標で判定: 先端 < 第二関節 なら伸びている)
            tip_ids = [8, 12, 16, 20]
            pip_ids = [6, 10, 14, 18]
            
            for tip, pip in zip(tip_ids, pip_ids):
                if lm_list[tip][2] < lm_list[pip][2]:
                    fingers.append(1) # Open
                else:
                    fingers.append(0) # Close
        
        return lm_list, fingers

    def classify_gesture(self, fingers):
        """
        指の状態リスト[親, 人, 中, 薬, 小]からジェスチャ名を返す
        """
        #  ギミック1: キツネ (人差し指と小指が立ち、中・薬が曲がる)
        if fingers == [0, 1, 0, 0, 1] or fingers == [1, 1, 0, 0, 1]:
            return "FOX"
        
        # [cite: 12] ギミック2: 鉛筆 (人差し指のみ立つ)
        if fingers == [0, 1, 0, 0, 0] or fingers == [1, 1, 0, 0, 0]:
            return "PENCIL"
            
        #  ギミック1: ハト (親指同士を絡める想定だが、簡易的に親指・手のひらを開いている状態とする)
        # ※ハトは両手の組み合わせが必要なため、Main側で判定補助を行う
        if fingers == [1, 1, 1, 1, 1]: 
            return "OPEN" # [cite: 13] ギミック3: はじきモード用

        return "UNKNOWN"