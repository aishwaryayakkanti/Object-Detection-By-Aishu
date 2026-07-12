import cv2
import os
import pathlib
import numpy as np
import tensorflow as tf
from PIL import Image

from object_detection.utils import ops as utils_ops
from object_detection.utils import label_map_util
from object_detection.utils import visualization_utils as vis_util

# patch tf1 into `utils.ops`
utils_ops.tf = tf.compat.v1
tf.gfile = tf.io.gfile

def load_model(model_name):
  base_url = 'http://download.tensorflow.org/models/object_detection/'
  model_file = model_name + '.tar.gz'
  model_dir = tf.keras.utils.get_file(
    fname=model_name, 
    origin=base_url + model_file,
    untar=True)

  model_dir = pathlib.Path(model_dir)
  saved_model_path = model_dir / "saved_model"
  if not saved_model_path.exists():
    saved_model_path = model_dir / model_name / "saved_model"

  model = tf.saved_model.load(str(saved_model_path))
  model = model.signatures['serving_default']
  return model

def run_inference_for_single_image(model, image):
  image = np.asarray(image)
  input_tensor = tf.convert_to_tensor(image)
  input_tensor = input_tensor[tf.newaxis,...]
  output_dict = model(input_tensor)

  raw_num_detections = output_dict.pop('num_detections')
  if hasattr(raw_num_detections, 'numpy'):
    raw_num_detections = raw_num_detections.numpy()
  if isinstance(raw_num_detections, np.ndarray):
    num_detections = int(raw_num_detections.flat[0])
  else:
    num_detections = int(raw_num_detections)

  output_dict = {key:value[0, :num_detections].numpy() 
                 for key,value in output_dict.items()}
  output_dict['num_detections'] = num_detections
  output_dict['detection_classes'] = output_dict['detection_classes'].astype(np.int64)
   
  if 'detection_masks' in output_dict:
    detection_masks_reframed = utils_ops.reframe_box_masks_to_image_masks(
              output_dict['detection_masks'], output_dict['detection_boxes'],
               image.shape[0], image.shape[1])      
    detection_masks_reframed = tf.cast(detection_masks_reframed > 0.5,
                                       tf.uint8)
    output_dict['detection_masks_reframed'] = detection_masks_reframed.numpy()
    
  return output_dict

def main():
  print("Loading label map...")
  PATH_TO_LABELS = 'models/research/object_detection/data/mscoco_label_map.pbtxt'
  category_index = label_map_util.create_category_index_from_labelmap(PATH_TO_LABELS, use_display_name=True)

  print("Loading SSD MobileNet v1 model...")
  model_name = 'ssd_mobilenet_v1_coco_2017_11_17'
  detection_model = load_model(model_name)

  print("Opening webcam...")
  cap = cv2.VideoCapture(0)
  if not cap.isOpened():
    print("Error: Could not open webcam.")
    return

  print("\n==============================================")
  print("Webcam is open!")
  print(" -> Press SPACEBAR to capture your photo.")
  print(" -> Press ESC to close without capturing.")
  print("==============================================\n")

  captured_frame = None

  while True:
    ret, frame = cap.read()
    if not ret:
      print("Failed to grab frame.")
      break

    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)

    # Show live feed
    cv2.imshow("Webcam Live Feed - Press SPACE to capture", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27: # ESC key
      print("Cancelled.")
      break
    elif key == 32: # SPACE key
      captured_frame = frame.copy()
      print("Photo captured!")
      break

  cap.release()
  cv2.destroyAllWindows()

  if captured_frame is not None:
    print("Running object detection on your captured photo...")
    # Convert BGR (OpenCV) to RGB (PIL/TensorFlow)
    rgb_frame = cv2.cvtColor(captured_frame, cv2.COLOR_BGR2RGB)
    
    # Run object detection
    output_dict = run_inference_for_single_image(detection_model, rgb_frame)
    
    # Visualize detection results on the image
    vis_util.visualize_boxes_and_labels_on_image_array(
        rgb_frame,
        output_dict['detection_boxes'],
        output_dict['detection_classes'],
        output_dict['detection_scores'],
        category_index,
        instance_masks=output_dict.get('detection_masks_reframed', None),
        use_normalized_coordinates=True,
        line_thickness=8)

    # Save to Images/live_webcam_aishu.png
    output_dir = pathlib.Path('Images')
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'live_webcam_aishu.png'
    
    output_img = Image.fromarray(rgb_frame)
    output_img.save(output_path)
    print(f"\nSuccess! Your detection image has been saved to: {output_path}")
    print("Webcam capture successfully completed!")

if __name__ == "__main__":
  main()
