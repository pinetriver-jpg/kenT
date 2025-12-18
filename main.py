import cv2
import math
from hand_module import HandDetector
from particle_module import ParticleSystem

def main():
    # ---------------------------------------------------------
    # 1. 高画質設定でのカメラ起動
    # ---------------------------------------------------------
    # Windowsで解像度変更を有効にするため cv2.CAP_DSHOW を追加
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    if not cap.isOpened():
        # DSHOWで開けなかった場合のフォールバック
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("エラー: カメラが見つかりません。")
            return

    # ★ここで解像度を指定します★
    # 1280x720 (HD) に設定。PCスペックに余裕があれば 1920x1080 も可。
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 実際に設定されたサイズを取得（カメラが対応していない場合、数値が変わることがあるため）
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"カメラ解像度: {width}x{height}")

    # ---------------------------------------------------------
    # 2. 初期化
    # ---------------------------------------------------------
    detector = HandDetector(max_hands=2)
    particle_sys = ParticleSystem(width, height)
    
    is_fox_spawned = False
    
    print("Start: 'q'キーで終了")

    while True:
        success, img = cap.read()
        if not success:
            break
        
        # 鏡のように表示するため左右反転
        img = cv2.flip(img, 1)
        
        all_landmarks = detector.find_hands(img)
        
        repel_targets = []
        hands_info = [] # ハート判定用の詳細リスト

        # 左右ラベル情報の取得
        multi_handedness = None
        if hasattr(detector, 'results') and detector.results and detector.results.multi_handedness:
            multi_handedness = detector.results.multi_handedness

        if all_landmarks and multi_handedness:
            # zipでランドマークと左右ラベルを同時に処理
            for hand_lms, hand_label_info in zip(all_landmarks, multi_handedness):
                lm_list, fingers = detector.get_hand_data(img, hand_lms)
                gesture = detector.classify_gesture(fingers)
                
                # ラベル取得 (Left / Right)
                hand_label = hand_label_info.classification[0].label
                
                wrist_x, wrist_y = lm_list[0][1], lm_list[0][2]
                index_x, index_y = lm_list[8][1], lm_list[8][2]
                middle_base_x, middle_base_y = lm_list[9][1], lm_list[9][2]
                
                hands_info.append({
                    "x": index_x, 
                    "y": index_y, 
                    "label": hand_label
                })

                # 画面へのデバッグ表示（文字を少し小さく調整）
                info_text = f"{hand_label}: {gesture}"
                cv2.putText(img, info_text, (wrist_x - 10, wrist_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # --- ギミック処理 ---
                if gesture == "FOX":
                    if not is_fox_spawned:
                        particle_sys.spawn_shape(wrist_x, wrist_y, "FOX")
                        is_fox_spawned = True
                
                elif gesture == "PENCIL":
                    particle_sys.spawn_shape(index_x, index_y, "PENCIL")
                
                elif gesture == "OPEN":
                    repel_targets.append((middle_base_x, middle_base_y))
                    is_fox_spawned = False

            # --- ハート判定（左右の手ペア必須） ---
            if len(hands_info) == 2:
                h1 = hands_info[0]
                h2 = hands_info[1]
                
                # ラベルが異なる（左手と右手）場合のみ判定
                if h1["label"] != h2["label"]:
                    # 距離計算
                    distance = math.hypot(h2["x"] - h1["x"], h2["y"] - h1["y"])
                    
                    # 判定距離を少し広めに設定（高画質化でピクセル数が増えたため 50 -> 80 くらいに調整）
                    if distance < 80:
                        center_x = (h1["x"] + h2["x"]) // 2
                        center_y = (h1["y"] + h2["y"]) // 2
                        particle_sys.spawn_shape(center_x, center_y, "HEART")

        # -----------------------------------------------------
        # 描画更新
        # -----------------------------------------------------
        # 現在の手の位置リストを作成
        current_hand_positions = [(h["x"], h["y"]) for h in hands_info]
        
        # パーティクル更新
        particle_sys.update_and_draw(img, repel_targets, current_hand_positions)
        
        # ウィンドウサイズ調整（画面からはみ出る場合は縮小表示）
        # ※キャンバス自体は高画質のままですが、PC画面で見やすいように表示だけ小さくする処理を入れることも可能です。
        # 今回はそのまま表示します。
        
        cv2.imshow("Camera View (Debug)", img)
        cv2.imshow("Art Canvas", particle_sys.canvas)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()