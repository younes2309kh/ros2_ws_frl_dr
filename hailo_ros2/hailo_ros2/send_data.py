import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import asyncio
import websockets
import json
import base64
import threading

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from hailo_platform import (
    HEF,
    VDevice,
    InferVStreams,
    InputVStreamParams,
    OutputVStreamParams,
)

CLASS_NAMES = ['nid']
CONF_THRESHOLD = 0.35
WS_PORT = 8765


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right  = int(round(dw - 0.1)), int(round(dw + 0.1))
    img_padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )
    return img_padded, r, (left, top)



# WebSocket server 

class WebSocketServer:
    def __init__(self):
        self.clients = set()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._serve())

    async def _serve(self):
        async with websockets.serve(self._handler, "0.0.0.0", WS_PORT):
            print(f"[WS] Server started on port {WS_PORT}")
            await asyncio.Future()  # run forever

    async def _handler(self, websocket):
        self.clients.add(websocket)
        print(f"[WS] Client connected: {websocket.remote_address}")
        try:
            await websocket.wait_closed()
        finally:
            self.clients.discard(websocket)
            print(f"[WS] Client disconnected")

    def broadcast(self, payload: str):
        """Called from ROS thread"""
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



# ROS2 
class HailoWsNode(Node):

    def __init__(self):
        super().__init__('hailo_ws_node')

        
        self.hef = HEF("/home/drone/ros2_ws/src/hailo_ros2/model/model.hef")
        self.vdevice = VDevice()
        self.network_group = self.vdevice.configure(self.hef)[0]

        self.input_name  = self.hef.get_input_vstream_infos()[0].name
        output_infos     = self.hef.get_output_vstream_infos()
        self.output_name = output_infos[0].name

        self.input_params  = InputVStreamParams.make(self.network_group)
        self.output_params = OutputVStreamParams.make(self.network_group)

        self.infer_pipeline = InferVStreams(
            self.network_group, self.input_params, self.output_params
        )
        self.activation = self.network_group.activate()
        self.activation.__enter__()

        # WebSocket server 
        self.ws_server = WebSocketServer()

        # ROS subscriber 
        self.bridge = CvBridge()
        self.frame_count = 0
        self.total_detections = 0

        
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw', 
            self.image_callback,
            10
        )

        self.get_logger().info(" Hailo WebSocket node started")

    
    def image_callback(self, msg: Image):
        # Convert ROS Image → OpenCV BGR
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.frame_count += 1

        # Preprocess 
        img_lb, ratio, (pad_x, pad_y) = letterbox(frame, (640, 640))
        img_rgb    = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        input_data = np.expand_dims(img_rgb.astype(np.uint8), axis=0)

        #  Inference 
        with self.infer_pipeline as infer:
            output = infer.infer({self.input_name: input_data})

        #  get bbox list 
        bboxes = self.postprocess(output)
        self.total_detections += len(bboxes)

        if len(bboxes) > 0 or self.frame_count % 30 == 0:
            self.get_logger().info(
                f"Frame {self.frame_count}: {len(bboxes)} detections"
            )

        # Encode image 
        _, buffer = cv2.imencode(
            '.jpg', img_lb,
            [cv2.IMWRITE_JPEG_QUALITY, 75]  # 75 = good balance speed/quality
        )
        img_b64 = base64.b64encode(buffer).decode('utf-8')

        #image + bboxes TOGETHER)
        payload = json.dumps({
            "frame":  self.frame_count,
            "image":  img_b64,
            "bboxes": bboxes          
        })

        # Send 
        self.ws_server.broadcast(payload)

    
    def postprocess(self, output) -> list:
        """Returns list of bbox dicts for this frame."""
        bboxes = []

        nms_output = output.get(self.output_name, list(output.values())[0])

        batch_results = None
        if isinstance(nms_output, list):
            if len(nms_output) > 0:
                batch_results = nms_output[0]
        else:
            arr = np.array(nms_output)
            while len(arr.shape) > 2:
                arr = arr[0]
            batch_results = [arr]

        if batch_results is None:
            return bboxes

        if not isinstance(batch_results, (list, tuple)):
            batch_results = [batch_results]

        for class_id, class_dets in enumerate(batch_results):
            class_dets = np.array(class_dets)
            if class_dets.size == 0:
                continue
            if len(class_dets.shape) == 1:
                class_dets = class_dets.reshape(1, -1)

            for det in class_dets:
                if len(det) < 5:
                    continue

                y1, x1, y2, x2, score = det[:5]   # Hailo NMS order

                if score < CONF_THRESHOLD:
                    continue

                label = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) \
                        else f"id{class_id}"

                bboxes.append({
                    "label":      label,
                    "confidence": round(float(score), 3),
                    # normalized 0-1 coords (Android scales to screen size)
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