# Talking through the demo
**Opening.** “We wanted to see how far we could get with the camera on a normal laptop. The idea was to let someone either tell an arm which way to go or guide it by moving their own arm.”

**0:00–0:08, recorded hand.** “The left side is public recorded footage. The points come from MediaPipe. Watch the small yellow dot in the map: when the system accepts the upward point, the tool moves up in that map while staying at the same physical height.”

**0:08–0:17, commands and gripper.** “Here we used a fixed sequence of real hand photos, so anyone can repeat the same run. The orange cross is the target. The system reads the pixels, reaches the target, then responds to a fist and a V sign by closing and opening the gripper.”

**0:17–0:30, arm mode.** “Now the person is moving their right arm in a public exercise clip. We take the wrist relative to the shoulder. The robot's tool follows that movement across the plane. The camera didn't provide a usable pose on every frame, so the control includes a hold and re-enable rule.”

**Results.** “The robot passed all 24 scripted target trials. The photographs were a harder check: 27 of 35 commands were correct, counting missing hands as misses. What we still need is the volunteer comparison. These videos show that the software works with real images; they can't tell us which mode a person finds easier.”
