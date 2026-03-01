import cv2


class CameraBroadcaster:
    """
    Simple camera viewer.

    On macOS, it's safest to run the OpenCV window loop in the main thread.
    Use the ``run()`` method (blocking) from your main script.
    """

    def __init__(self, camera_index: int = 0, window_name: str = "Robot View"):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"[CAMERA] Cannot open camera at index {camera_index}")

        self.window_name = window_name
        self.running = False

    def run(self):
        """
        Blocking loop that shows the camera feed until 'q' is pressed
        or ``stop()`` is called.
        """
        self.running = True
        try:
            while self.running:
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    # Failed to grab a frame; avoid calling imshow on None
                    continue

                try:
                    cv2.imshow(self.window_name, frame)
                except cv2.error as e:
                    # If the GUI backend has an issue, break cleanly
                    print(f"[CAMERA] OpenCV imshow error: {e}")
                    break

                # 1ms wait keeps window responsive and lets us catch key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("[CAMERA] 'q' pressed, stopping camera.")
                    break
        finally:
            self.stop()

    def stop(self):
        """Request the loop to stop and release resources."""
        if not self.running and (self.cap is None or not self.cap.isOpened()):
            return

        print("[CAMERA] Stopping camera and closing windows...")
        self.running = False
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Simple demo: open the camera view and press 'q' to quit.
    cam = CameraBroadcaster(camera_index=0, window_name="Robot View")
    cam.run()
