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

# Patch the location of gfile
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
  # The input needs to be a tensor, convert it using `tf.convert_to_tensor`.
  input_tensor = tf.convert_to_tensor(image)
  # The model expects a batch of images, so add an axis with `tf.newaxis`.
  input_tensor = input_tensor[tf.newaxis,...]

  # Run inference
  output_dict = model(input_tensor)

  # All outputs are batches tensors.
  # Convert to numpy arrays, and take index [0] to remove the batch dimension.
  # We're only interested in the first num_detections.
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

  # detection_classes should be ints.
  output_dict['detection_classes'] = output_dict['detection_classes'].astype(np.int64)
   
  # Handle models with masks:
  if 'detection_masks' in output_dict:
    # Reframe the the bbox mask to the image size.
    detection_masks_reframed = utils_ops.reframe_box_masks_to_image_masks(
              output_dict['detection_masks'], output_dict['detection_boxes'],
               image.shape[0], image.shape[1])      
    detection_masks_reframed = tf.cast(detection_masks_reframed > 0.5,
                                       tf.uint8)
    output_dict['detection_masks_reframed'] = detection_masks_reframed.numpy()
    
  return output_dict

def show_inference(model, image_path, category_index, output_dir):
  print(f"Running inference on {image_path.name}...")
  # the array based representation of the image will be used later in order to prepare the
  # result image with boxes and labels on it.
  image_np = np.array(Image.open(image_path))
  # Actual detection.
  output_dict = run_inference_for_single_image(model, image_np)
  # Visualization of the results of a detection.
  vis_util.visualize_boxes_and_labels_on_image_array(
      image_np,
      output_dict['detection_boxes'],
      output_dict['detection_classes'],
      output_dict['detection_scores'],
      category_index,
      instance_masks=output_dict.get('detection_masks_reframed', None),
      use_normalized_coordinates=True,
      line_thickness=8)

  output_img = Image.fromarray(image_np)
  output_path = output_dir / image_path.name
  output_img.save(output_path)
  print(f"Saved inference result to {output_path}")

def main():
  print("Loading label map...")
  PATH_TO_LABELS = 'models/research/object_detection/data/mscoco_label_map.pbtxt'
  category_index = label_map_util.create_category_index_from_labelmap(PATH_TO_LABELS, use_display_name=True)

  PATH_TO_TEST_IMAGES_DIR = pathlib.Path('models/research/object_detection/test_images')
  TEST_IMAGE_PATHS = sorted([p for p in PATH_TO_TEST_IMAGES_DIR.glob("*.jpg") if p.is_file()])

  output_dir = pathlib.Path('output_images')
  output_dir.mkdir(exist_ok=True)

  print(f"Found test images: {[p.name for p in TEST_IMAGE_PATHS]}")

  print("\nLoading SSD MobileNet v1 model...")
  model_name = 'ssd_mobilenet_v1_coco_2017_11_17'
  detection_model = load_model(model_name)

  for image_path in TEST_IMAGE_PATHS:
    show_inference(detection_model, image_path, category_index, output_dir)

  print("\nLoading Instance Segmentation (Mask R-CNN) model...")
  masking_model = load_model("mask_rcnn_inception_resnet_v2_atrous_coco_2018_01_28")

  for image_path in TEST_IMAGE_PATHS:
    print(f"Running Mask R-CNN inference on {image_path.name}...")
    image_np = np.array(Image.open(image_path))
    output_dict = run_inference_for_single_image(masking_model, image_np)
    vis_util.visualize_boxes_and_labels_on_image_array(
        image_np,
        output_dict['detection_boxes'],
        output_dict['detection_classes'],
        output_dict['detection_scores'],
        category_index,
        instance_masks=output_dict.get('detection_masks_reframed', None),
        use_normalized_coordinates=True,
        line_thickness=8)
    output_img = Image.fromarray(image_np)
    output_path = output_dir / f"mask_{image_path.name}"
    output_img.save(output_path)
    print(f"Saved Mask R-CNN result to {output_path}")

  print("\nDetection completed successfully! Outputs are saved in 'output_images' folder.")

if __name__ == "__main__":
  main()
