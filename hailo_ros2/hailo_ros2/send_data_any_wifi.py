import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import asyncio
import websockets
import json
import base64
import threading
import socket
import time

from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from hailo_platform import HEF, VDevice, InferVStreams, InputVStreamParams, OutputVStreamParams

CLASS_NAMES = ['nid']
CONF_THRESHOLD = 0.35
WS_PORT = 8765
BROADCAST_PORT = 37020



def get_current_ip():
    """
    Opens a fake UDP connection to Google DNS (8.8.8.8).
    Never actually sends anything — just tricks the OS into
    picking the correct network interface, then reads the
    local IP from that socket. Works on any WiFi automatically.
    """
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


def udp_broadcaster():
    """
    Runs in a background thread forever.
    Every 2 seconds it:
      - reads the current IP (handles WiFi changes)
      - sends "DRONE_WS:192.168.x.x:8765" to the broadcast
        address — every device on the same WiFi receives it
    """
    while True:
        try:
            ip = get_current_ip()
            if ip:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                msg = f"DRONE_WS:{ip}:{WS_PORT}".encode()
                sock.sendto(msg, ('<broadcast>', BROADCAST_PORT))
                sock.close()
        except Exception:
            pass
        time.sleep(2)



class WebSocketServer:
    def __init__(self):
        self.clients = set()
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._serve())

    async def _serve(self):
        async with websockets.serve(self._handler, "0.0.0.0", WS_PORT):
            await asyncio.Future()

    async def _handler(self, websocket):
        self.clients.add(websocket)
        try:
            await websocket.wait_closed()
        finally:
            self.clients.discard(websocket)

    def broadcast(self, payload: str):
        if not self.clients:
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(payload), self.loop)

    async def _broadcast(self, payload: str):
        dead = set()
        for ws in self.clients.copy():
            try:
                await ws.send(payload)
            except Exception:
                dead.add(ws)
        self.clients -= dead


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2
    img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right  = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(img_resized, top, bottom, left, right,
                               cv2.BORDER_CONSTANT, value=color), r, (left, top)



class HailoWsNode(Node):

    def __init__(self):
        super().__init__('hailo_ws_node')

        # Hailo setup
        self.hef = HEF("/home/drone/ros2_ws/src/hailo_ros2/model/model.hef")
        self.vdevice = VDevice()
        self.network_group = self.vdevice.configure(self.hef)[0]
        self.input_name  = self.hef.get_input_vstream_infos()[0].name
        self.output_name = self.hef.get_output_vstream_infos()[0].name
        self.input_params  = InputVStreamParams.make(self.network_group)
        self.output_params = OutputVStreamParams.make(self.network_group)
        self.infer_pipeline = InferVStreams(self.network_group,
                                            self.input_params, self.output_params)
        self.activation = self.network_group.activate()
        self.activation.__enter__()

        # Start UDP broadcaster in background
        threading.Thread(target=udp_broadcaster, daemon=True).start()
        self.get_logger().info("UDP broadcaster started")

        # Start WebSocket server in background
        self.ws_server = WebSocketServer()
        self.get_logger().info(f"WebSocket server started on port {WS_PORT}")

        # ROS camera subscriber
        self.bridge = CvBridge()
        self.frame_count = 0
        self.create_subscription(Image, '/camera/image_raw',
                                  self.image_callback, 10)
        self.get_logger().info("Ready — waiting for camera frames")

    def image_callback(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.frame_count += 1

        # Preprocess
        img_lb, _, _ = letterbox(frame, (640, 640))
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        input_data = np.expand_dims(img_rgb.astype(np.uint8), axis=0)

        # Inference
        with self.infer_pipeline as infer:
            output = infer.infer({self.input_name: input_data})

        # Postprocess → bbox list
        bboxes = self.postprocess(output)

        # Encode image as JPEG base64
        _, buffer = cv2.imencode('.jpg', img_lb, [cv2.IMWRITE_JPEG_QUALITY, 75])
        img_b64 = base64.b64encode(buffer).decode('utf-8')

        # Send image + bboxes together as one JSON message
        payload = json.dumps({
            "frame":  self.frame_count,
            "image":  img_b64,
            "bboxes": bboxes
        })
        self.ws_server.broadcast(payload)

    def postprocess(self, output) -> list:
        bboxes = []
        nms_output = output.get(self.output_name, list(output.values())[0])
        batch = nms_output[0] if isinstance(nms_output, list) else [np.array(nms_output)[0]]
        if not isinstance(batch, (list, tuple)):
            batch = [batch]
        for class_id, dets in enumerate(batch):
            dets = np.array(dets)
            if dets.size == 0:
                continue
            if len(dets.shape) == 1:
                dets = dets.reshape(1, -1)
            for det in dets:
                if len(det) < 5:
                    continue
                y1, x1, y2, x2, score = det[:5]
                if score < CONF_THRESHOLD:
                    continue
                label = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"id{class_id}"
                bboxes.append({
                    "label": label,
                    "confidence": round(float(score), 3),
                    "x1": round(float(x1), 4),
                    "y1": round(float(y1), 4),
                    "x2": round(float(x2), 4),
                    "y2": round(float(y2), 4),
                })
        return bboxes

    def destroy_node(self):
        try:
            self.activation.__exit__(None, None, None)
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = HailoWsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()