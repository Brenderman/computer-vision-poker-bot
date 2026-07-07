import cv2
from card_detector import CardDetector
from poker_engine   import montecarlo

MODEL_PATH    = "best_card_cnn.pth"
CLASS_MAP     = "class_to_idx.json"
WEBCAM_INDEX  = 0
TARGET_FPS    = 30
MIN_HAND_CARDS = 2   
GREEN  = (50,  205,  50)
ORANGE = (0,   165, 255)
WHITE  = (255, 255, 255)
BLACK  = (0,     0,   0)
DARK   = (20,   20,  20)


def hud(frame, stable_cards, equity):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), DARK, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    if len(stable_cards) >= MIN_HAND_CARDS:
        hand      = stable_cards[:2]
        community = stable_cards[2:7]

        htxt  = f"HAND: {' '.join(hand)}"
        btxt = f"BOARD: {' '.join(community) if community else '---'}"
        ptxt  = f"WIN: {equity:.1f}%"
        color     = GREEN if equity >= 50 else ORANGE

        cv2.putText(frame, htxt,  (15, 35),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, WHITE,  1, cv2.LINE_AA)
        cv2.putText(frame, btxt, (15, 65),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, WHITE,  1, cv2.LINE_AA)
        cv2.putText(frame, ptxt,  (w - 220, 55),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, color,  2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Show your hole cards to the camera...",
                    (15, 55), cv2.FONT_HERSHEY_DUPLEX, 0.7, ORANGE, 1, cv2.LINE_AA)

    badge = f"Stable: {len(stable_cards)}/7"
    cv2.putText(frame, badge, (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)

    return frame


def main():
    detector = CardDetector(MODEL_PATH, CLASS_MAP)
    cap      = cv2.VideoCapture(WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    equity = 0.0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        _, stable_cards, annotated = detector.detect(frame)

        if len(stable_cards) >= MIN_HAND_CARDS:
            try:
                equity = montecarlo(
                    stable_cards[:2],
                    stable_cards[2:7],
                    iterations=600,       
                )
            except Exception as e:
                print(f"[engine error] {e}")

        annotated = hud(annotated, stable_cards, equity)

        cv2.imshow("Poker Assistant", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()