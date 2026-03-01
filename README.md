## Voice conrrolled robotic hand (arm)

This project aims to explore and research robotics and how communication between the control and the robot works. In this voice, we tried to implement human robot interaction via voice command. We use local AI model (whisper and vosk) and translate the speed to text live and intercept commands from them,

Upon interception of the command, we send the command to the robot to behave in a certain way.

Supported commands:

### Go to start pose (init)
- “initialize”, “initialize robot”
### Movement (XYZ)
- Left: “go left”, “go left 5 or10 steps”
- Right: “go right”, “go right 5 or 10 steps”
- Up: “go up”, “go up <steps>”
- Down: “go down”, “go down <steps>”
- Forward: “go forward”, “go forward <steps>”
- Back: “go back”, “go back <steps>”
### Base rotation
- Rotate left: “rotate left <steps>”
- Rotate right: “rotate right <steps>”
### Gripper / clamp
- Open: “open”, “open gripper”, “open clamp”
- Close: “close”, “close gripper”, “close clamp”
### Light / LED
- Light on: “light on”, “lights on”, “led on”, “turn on the light”, “turn the light on”, “turn on the lights”, “turn the lights on”
- Light off: “light off”, “lights off”, “led off”, “turn off the light”, “turn the light off”, “turn off the lights”, “turn the lights off”
