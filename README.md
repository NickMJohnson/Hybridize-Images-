# Hybridize Images - Project for Computer Vision @ Cornell

An implementation of hybrid image generation from scratch using Python and NumPy, based on the SIGGRAPH 2006 paper [*Hybrid Images*](http://olivalab.mit.edu/publications/OlivaTorralb_Hybrid_Siggraph06.pdf) by Oliva, Torralba, and Schyns.

Hybrid images are static images that change in interpretation depending on viewing distance. Up close, high-frequency details dominate. From a distance, only the low-frequency content is visible. By blending the high-frequency component of one image with the low-frequency component of another, a single image carries two different perceptions.

![Hybrid Image](hybrid_image.jpg)
> Look at this image from close up, then step back. What changes?

## How It Works

The pipeline implements five core functions in `hybrid.py`, each building on the previous:

1. **`cross_correlation_2d`** — applies an arbitrary m×n kernel to a grayscale or RGB image using zero-padding
2. **`convolve_2d`** — performs true 2D convolution by flipping the kernel before cross-correlation
3. **`gaussian_blur_kernel_2d`** — generates a normalized 2D Gaussian kernel for a given sigma, height, and width
4. **`low_pass`** — blurs an image via Gaussian convolution, suppressing high frequencies
5. **`high_pass`** — subtracts the low-pass result from the original, retaining only fine details

The provided `create_hybrid_image` function combines a low-pass filtered image with a high-pass filtered image, with tunable mix ratio and scale factor.

**Example:** blending a dog (low-pass) and a cat (high-pass):

| Low Frequencies | High Frequencies |
|:-:|:-:|
| ![Low](low_frequencies.jpg) | ![High](high_frequencies.jpg) |

Progressively downsampled to visualize the effect at different distances:

![Scales](cat_hybrid_image_scales.jpg)

## Installation

Requires Python 3.8. Install dependencies via:

```bash
conda create -n cs4670_env python=3.8 -y
conda activate cs4670_env
pip install -r PA1/requirements.txt
```

## Usage

**Launch the GUI** to align image pairs and tune filter parameters:

```bash
cd PA1
python gui.py -t resources/sample-correspondance.json -c resources/sample-config.json
```

**Run the test suite:**

```bash
cd PA1
python -m unittest test.py
```

## Project Structure

```
PA1/
  hybrid.py           # Core implementation
  gui.py              # Interactive alignment and tuning GUI
  test.py             # Unit tests
  resources/          # Sample images and configs
  requirements.txt    # Python dependencies
```

## Dependencies

- numpy 1.24.4
- pillow 10.4.0
- opencv-python 4.8.1.78
- matplotlib 3.7.5
- scipy 1.10.1

## Credits

Assignment adapted from CS 4670: Introduction to Computer Vision at Cornell, originally developed by James Hays and Derek Hoiem, with starter code by Noah Snavely.
