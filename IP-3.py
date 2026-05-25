#import necessary libraries
import os
from scipy.fft import fft, ifft
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import time
import math
import numpy as np
import matplotlib.pyplot as plt
import csv
import pandas as pd
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import find_peaks
from scipy.fft import fft, ifft

# -----------------------------
# Choose ONE of these blocks
# -----------------------------

# REAL CAR (uncomment these two, comment simulator block)
from serial import Serial
import sounddevice

# SIMULATOR (uncomment these two, comment real-car block)
#from KITT_Simulator.serial_simulator import Serial
#from KITT_Simulator.sounddevice_simulator import sounddevice


# -----------------------------
# Helpers
# -----------------------------
def wrap_to_pi(a):
    """Wrap angle to [-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


### Student Version ###
class KITT_Dynamics:
    def __init__(self, mass, wheelbase, friction_coefficient, motor_force):
        self.mass = mass
        self.wheelbase = wheelbase
        self.friction_coefficient = friction_coefficient
        self.motor_force = motor_force

        self.position = np.array([0.0, 0.0])
        self.velocity = 0.0
        self.orientation = 0.0
        self.time = 0.0

    def update(self, motor_on, turn_radius, dt):
        F_motor = self.motor_force if motor_on else 0.0
        self.velocity = self.update_velocity(self.velocity, F_motor, self.mass, self.friction_coefficient, dt)
        self.orientation = self.update_orientation(self.orientation, self.velocity, turn_radius, dt)
        self.position = self.update_position(self.position, self.velocity, self.orientation, dt)
        self.time += dt

    def get_state(self):
        return {
            'position': self.position,
            'velocity': self.velocity,
            'orientation': self.orientation,
            'time': self.time
        }

    def update_velocity(velocity, F_motor, mass, friction_coefficient, dt):
        acceleration = (F_motor / mass) - (friction_coefficient / mass) * velocity
        velocity += acceleration * dt
        return velocity

    def update_orientation(orientation, velocity, turn_radius, dt):
        if turn_radius == 0:
            w = 0.0
        else:
            w = velocity / turn_radius
        orientation += w * dt
        return orientation

    def update_position(position, velocity, orientation, dt):
        position[0] += velocity * dt * np.cos(orientation)
        position[1] += velocity * dt * np.sin(orientation)
        return position


class Localization:
    def __init__(self, recording, refSignal, num_pulses, Fs):
        self.recording = recording

        # Your reference slicing (unchanged)
        ref_signal = refSignal[211200:214500]
        self.refSignal = ref_signal / np.max(np.abs(ref_signal))

        self.num_pulses = num_pulses
        self.Fs = Fs
        self.SPEED_CM_S = 34300.0  # cm/s

    def channel3(self, x, y):
        Nx = len(x)
        Ny = len(y)
        L = Ny + Nx - 1
        epsi = 0.01

        if Nx > Ny:
            y = np.concatenate((y, np.zeros(len(x) - len(y))))
        else:
            x = np.concatenate((x, np.zeros(len(y) - len(x))))

        Y = fft(y)
        X = fft(x)
        H = Y / X

        ii = np.absolute(X) < epsi * max(np.absolute(X))
        for index, i in enumerate(ii):
            if i:
                H[index] = 0

        h = np.real(ifft(H))
        h = h[0:L]
        return h

    def detect_pulses(self, signal, num_pulses):
        peaks, _ = find_peaks(signal, height=0.5 * np.max(np.abs(signal)), distance=20000)
        return peaks

    def estimate_TOAs(self, mic_ref_index=0):
        TOAs = {}

        distinct_pulses = self.detect_pulses(self.recording[:, mic_ref_index], self.num_pulses)
        if len(distinct_pulses) == 0:
            print("No pulses detected!")
            return {}

        if len(distinct_pulses) == 1:
            peak_index = distinct_pulses[0]
        else:
            peak_index = distinct_pulses[1]  # your current choice

        offset = 1000
        end_index = 8000
        segment_start = max(0, peak_index - offset)
        segment_end = peak_index + end_index

        for i in range(self.recording.shape[1]):
            current_rec_signal = self.recording[segment_start:segment_end, i]

            if np.max(np.abs(current_rec_signal)) != 0:
                current_rec_signal = current_rec_signal / np.max(np.abs(current_rec_signal))

            h_est = self.channel3(self.refSignal, current_rec_signal)
            peak_h_index = np.argmax(np.abs(h_est))
            toa = (segment_start + peak_h_index) / self.Fs

            TOAs[f'microphone_{i+1}'] = toa

        return TOAs

    def locate_source_2d(self, diffs):
        mic_array = np.array([
            [0,   0,   50],
            [470,   0, 50],
            [470, 470, 50],
            [0, 470,   50],
            [0,   230, 80]
        ])

       
        grid_res = 1  # 1 cm resolution
        x_coords = np.arange(0, 470 + grid_res, grid_res)
        y_coords = np.arange(0, 470 + grid_res, grid_res)
        grid_x, grid_y = np.meshgrid(x_coords, y_coords)
        
        
        points = np.vstack([grid_x.ravel(), grid_y.ravel(), np.zeros_like(grid_x.ravel())]).T
        
       
        distances = np.sqrt(np.sum((points[:, np.newaxis, :] - mic_array[np.newaxis, :, :])**2, axis=2))
        
        
        theo_diffs = distances[:, 0:1] - distances[:, 1:]
        
        measured_diffs = np.asarray(diffs)
        errors = np.mean((theo_diffs - measured_diffs)**2, axis=1)
        
        
        best_idx = np.argmin(errors)
        
        return points[best_idx, 0], points[best_idx, 1]

    def localization(self):
        toas_dict = self.estimate_TOAs()
        if not toas_dict:
            return None, None

        try:
            toa1 = toas_dict['microphone_1']
            toa2 = toas_dict['microphone_2']
            toa3 = toas_dict['microphone_3']
            toa4 = toas_dict['microphone_4']
            toa5 = toas_dict['microphone_5']
        except KeyError:
            print("Missing microphone data in TOA estimation.")
            return None, None

        diff_vector = self.SPEED_CM_S * np.array([
            toa1 - toa2,
            toa1 - toa3,
            toa1 - toa4,
            toa1 - toa5,
        ])

        x_car, y_car = self.locate_source_2d(diff_vector)
        return x_car, y_car


class KITT:
    def __init__(self, port, baudrate=115200):
        self.serial = Serial(port, baudrate, rtscts=True)

        carrier_frequency_value = 10000
        self.serial.write(b'F' + carrier_frequency_value.to_bytes(2, 'big') + b'\n')

        bit_frequency_value = 5000
        self.serial.write(b'B' + bit_frequency_value.to_bytes(2, 'big') + b'\n')

        desired_repetition_frequency = 2
        repetition_count_value = bit_frequency_value // desired_repetition_frequency
        repetition_count_value = max(repetition_count_value, 32)
        self.serial.write(b'R' + repetition_count_value.to_bytes(2, 'big') + b'\n')

        code_value = 0x12345678
        self.serial.write(b'C' + code_value.to_bytes(4, 'big') + b'\n')

        time.sleep(3)

    def send_command(self, command):
        self.serial.write(command.encode())

    def set_speed(self, speed):
        self.send_command(f'M{speed}\n')

    def set_angle(self, angle):
        self.send_command(f'D{angle}\n')

    def stop(self):
        self.set_speed(150)
        self.set_angle(150)

    def read_distance_sensors(self):
        _ = self.serial.write(b'S\n')
        status = self.serial.read_until(b'\n').decode('utf-8')

        dist_L = None
        dist_R = None
        for line in status.splitlines():
            if "Dist." in line:
                words = line.split()
                dist_L = float(words[3])
                dist_R = float(words[5])
                break

        print(f"Left Distance: {dist_L}")
        print(f"Right Distance: {dist_R}")

        if dist_L is None and dist_R is None:
            return None, None
        return dist_L, dist_R

    def read_microphones(self):
        print("audio recording...")
        #turn beacon on 
        self.serial.write(b'A1\n')
        print('BEACON IS ON')
        time.sleep(1)
        device_index = 1  # Replace with the correct device index from the list above
        Fs = 48000  # Sampling frequency
        duration_sec = 3
        N = Fs* duration_sec
        sounddevice.default.device = device_index
        sounddevice.default.channels = 5
        sounddevice.default.samplerate = Fs
        samples = sounddevice.rec(frames=N, samplerate=Fs,device=device_index, channels=5)
        sounddevice.wait() 
        # shape of samples will be (N, 5)
        sf.write("beacon31_recording.wav", samples, Fs)   # Automatically handles multichannel

        #turn beacon off
        self.serial.write(b'A0\n')
        print('BEACON IS OFF')
        time.sleep(0.2)

        # Store internally and return
        self.last_recording = samples
        #samples = samples / np.max(np.abs(samples)+ 1e-12)
        return samples

    def compute_steering_with_orientation(self, x_car, y_car, orientation, target_x, target_y, gain=25):
        desired = math.atan2(target_y - y_car, target_x - x_car)
        err = wrap_to_pi(desired - orientation)

        # simple saturating controller
        u = np.clip(err, -1.0, 1.0)
        steering = 150 + int(u * gain)
        return max(100, min(200, steering))

    def distance(self, x1, y1, x2, y2):
        return math.hypot(x1 - x2, y1 - y2)

    def inside_field(self, x, y):
        return (0 <= x <= 480) and (0 <= y <= 480)

    def close(self):
        self.serial.close()


def autonomous_driving(kitt, Localization):
    #Fs, refSignal = wavfile.read("files/Student Recordings/beacon20_ref_mono.wav")
    Fs, refSignal = wavfile.read("C:/Users/safwa/Documents/GIT/A.K.07/Student Code/beacon20_ref_mono.wav") #reference signal of the beacon, created by recording a beacon tick from the car, directly infornt of a mic in mono

    x_car, y_car = 100.0, 27.0 #initial given position of the car
    x_target, y_target = 320.0, 215.0 #given target position
    #x_target, y_target = 100.0, 412.0

    STOP_INTERVAL = 1.5
    last_stop_time = time.time()
    start_time = time.time()
    MAX_RUNTIME = 1200.0

    GOAL_TOLERANCE = 30.0
    FORWARD_SPEED = 160
    FORWARD_SPEED_CIRCLING = 160
    FORWARD_CENTER_SPEED = 160
    BACKWARD_SPEED_1 = 140
    BACKWARD_SPEED_2 = 140
    CIRCLE_ANGLE = 125
    FIELD_CENTER_X = 240
    FIELD_CENTER_Y = 240
    OBJECT_DISTANCE = 10.0
    BREAK_DISTANCE = 250.0
    STABILIZATION_TIME = 1.3
    stabilize_start_time = None

    NUM_PULSES = 4

    # -----------------------------
    # Orientation state (NEW)
    # -----------------------------
    #orientation = 0.0  # radians (initial guess) (pointing along +x)
    orientation = math.pi / 2 #90° left (pointing along +y):
    #orientation = -math.pi / 2 #90° right (pointing along -y):
    prev_t = time.time()
    last_steering = 150
    last_speed = 150

    # Turn model proxies (tune if needed)
    R_MIN_CM = 100.0     # smaller => turns more in model
    V_FWD_CM_S = 60.0   # forward speed proxy
    V_BWD_CM_S = -60.0  # backward speed proxy

    state = "GO_TO_CENTER"

    while True:
        current_time = time.time()

        # dt update (NEW)
        dt = current_time - prev_t
        prev_t = current_time

        if current_time - start_time > MAX_RUNTIME:
            print("TIMEOUT — stopping")
            kitt.stop()
            break

        dist = kitt.distance(x_car, y_car, x_target, y_target)
        if dist <= GOAL_TOLERANCE:
            print("TARGET_REACHED")
            kitt.stop()
            break

        if current_time - last_stop_time >= STOP_INTERVAL:
            kitt.stop()
            time.sleep(0.1)

            recording = kitt.read_microphones()
            loc = Localization(recording, refSignal, NUM_PULSES, Fs)
            result = loc.localization()

            dist_L, dist_R = kitt.read_distance_sensors()
            vals = [d for d in (dist_L, dist_R) if d is not None]
            dist_min = min(vals) if vals else float("inf")

            if result != (None, None):
                x_car, y_car = result
                print(f"Car position: {x_car:.1f}, {y_car:.1f}")
            else:
                print("Localization failed. Using Last Position")

            dist = kitt.distance(x_car, y_car, x_target, y_target)

            if not kitt.inside_field(x_car, y_car):
                state = "RETURN_TO_FIELD"
                stabilize_start_time = None
            elif state == "RETURN_TO_FIELD":
                state = "STABILIZE_IN_FIELD"
                stabilize_start_time = time.time()
            elif state == "STABILIZE_IN_FIELD":
                if time.time() - stabilize_start_time >= STABILIZATION_TIME:
                    if dist_min <= OBJECT_DISTANCE:
                        state = "BACK_UP"
                    elif dist <= BREAK_DISTANCE:
                        state = "GO_TO_TARGET"
                    else:
                        state = "CIRCLING"
            else:
                if dist_min <= OBJECT_DISTANCE:
                    state = "BACK_UP"
                elif dist <= BREAK_DISTANCE:
                    state = "GO_TO_TARGET"
                else:
                    state = "CIRCLING"

            last_stop_time = time.time()

        # -----------------------------
        # Control actions (UPDATED)
        # -----------------------------
        if state == "GO_TO_CENTER":
            print(f"Current state: {state}")
            steering_center = kitt.compute_steering_with_orientation(
                x_car, y_car, orientation, FIELD_CENTER_X, FIELD_CENTER_Y, gain=25
            )
            kitt.set_speed(FORWARD_CENTER_SPEED)
            kitt.set_angle(steering_center)
            last_speed = FORWARD_CENTER_SPEED
            last_steering = steering_center

        elif state == "CIRCLING":
            print(f"Current state: {state}")
            kitt.set_speed(FORWARD_SPEED_CIRCLING)
            kitt.set_angle(CIRCLE_ANGLE)
            last_speed = FORWARD_SPEED_CIRCLING
            last_steering = CIRCLE_ANGLE

        elif state == "RETURN_TO_FIELD":
            print(f"Current state: {state}")
            steering_return = kitt.compute_steering_with_orientation(
                x_car, y_car, orientation, FIELD_CENTER_X, FIELD_CENTER_Y, gain=25
            )
            kitt.set_speed(BACKWARD_SPEED_1)
            kitt.set_angle(steering_return)
            last_speed = BACKWARD_SPEED_1
            last_steering = steering_return

        elif state == "STABILIZE_IN_FIELD":
            print(f"Current state: {state}")
            steering_stab = kitt.compute_steering_with_orientation(
                x_car, y_car, orientation, FIELD_CENTER_X, FIELD_CENTER_Y, gain=25
            )
            kitt.set_speed(BACKWARD_SPEED_2)
            kitt.set_angle(steering_stab)
            last_speed = BACKWARD_SPEED_2
            last_steering = steering_stab

        elif state == "BACK_UP":
            print(f"Current state: {state}")
            kitt.set_angle(150)
            kitt.set_speed(BACKWARD_SPEED_1)
            last_speed = BACKWARD_SPEED_1
            last_steering = 150

        elif state == "GO_TO_TARGET":
            print(f"Current state: {state}")
            steering_target = kitt.compute_steering_with_orientation(
                x_car, y_car, orientation, x_target, y_target, gain=50
            )
            kitt.set_angle(steering_target)
            kitt.set_speed(FORWARD_SPEED)
            last_speed = FORWARD_SPEED
            last_steering = steering_target

        # -----------------------------
        # Orientation integration (NEW)
        # -----------------------------
        steer_norm = (last_steering - 150) / 50.0  # approx [-1, 1]
        if abs(steer_norm) < 1e-3:
            turn_radius = 1e12
        else:
            turn_radius = R_MIN_CM / steer_norm

        v_cm_s = V_FWD_CM_S if last_speed >= 150 else V_BWD_CM_S
        orientation = KITT_Dynamics.update_orientation(orientation, v_cm_s, turn_radius, dt)

        time.sleep(0.1)

if __name__ == "__main__":
    kitt = KITT("COM6")
    autonomous_driving(kitt, Localization)

