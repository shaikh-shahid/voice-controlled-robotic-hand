from roarm_serial import RoArmSerial  # or RoArmHTTP

robot = RoArmSerial("/dev/tty.usbserial-11430")   # or RoArmHTTP("192.168.4.1")

# Explicitly disable DEFA
robot.disable_defa()

# Single absolute move – pick a clearly visible different pose
robot.move_abs_xyz(200, 0, 200)

# Wait, do NOT send any further command
import time
time.sleep(5)
