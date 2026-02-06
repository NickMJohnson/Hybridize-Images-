import numpy as np

def cross_correlation_2d(img, kernel):
    '''Given a kernel of arbitrary m x n dimensions, with both m and n being
    odd, compute the cross correlation of the given image with the given
    kernel, such that the output is of the same dimensions as the image and that
    you assume the pixels out of the bounds of the image to be zero. Note that
    you need to apply the kernel to each channel separately, if the given image
    is an RGB image.

    Inputs:
        img:    Either an RGB image (height x width x 3) or a grayscale image
                (height x width) as a numpy array.
        kernel: A 2D numpy array (m x n), with m and n both odd (but may not be
                equal).

    Output:
        Return an image of the same dimensions as the input image (same width,
        height and the number of color channels)
    '''
    # TODO-BLOCK-BEGIN
    
    img_in = img.astype(np.float32, copy=False)
    kernel = kernel.astype(np.float32, copy=False)

    
    kern_h, kern_w = kernel.shape
    assert kern_h % 2 == 1 and kern_w % 2 == 1, "Kernel dimensions must be odd."

    #If kernel = 3x3 zero pad with 1, 5x5 with 2 
    #If kernel centered at border pixels, how many are needed to make kern_h x kern_w window 
    pad_h = kern_h // 2
    pad_w = kern_w // 2

    # Handle input dimension of grayscale to (H,W,1)
    if img_in.ndim == 2:
        img_work = img_in[:, :, None]
        squeeze_out = True
    elif img_in.ndim == 3 and img_in.shape[2] == 3:
        img_work = img_in
        squeeze_out = False
    else:
        raise ValueError("img dim wrong must be in form HxW or HxWx3")

    H, W, C = img_work.shape

    # Zero pad
    padded = np.pad(
        img_work,
        pad_width=((pad_h, pad_h), (pad_w, pad_w), (0, 0)),
        mode="constant",
        constant_values=0
    )

    out = np.zeros((H, W, C), dtype=np.float32)

    for y in range(H):
        for x in range(W):
            # neighborhood window
            window = padded[y:y+kern_h, x:x+kern_w, :]  # (kern_h, kern_w, C)
            # multiply kernel by window, sum over kern_h,kern_w
            #Kernel dimension (kern_h, kern_w) broadcast to (kern_h, kern_w, C)
            out[y, x, :] = np.sum(window * kernel[:, :, None], axis=(0, 1))

    if squeeze_out:
        return out[:, :, 0]
    return out
    # TODO-BLOCK-END

def convolve_2d(img, kernel):
    '''Use cross_correlation_2d() to carry out a 2D convolution.

    Inputs:
        img:    Either an RGB image (height x width x 3) or a grayscale image
                (height x width) as a numpy array.
        kernel: A 2D numpy array (m x n), with m and n both odd (but may not be
                equal).

    Output:
        Return an image of the same dimensions as the input image (same width,
        height and the number of color channels)
    '''
    # TODO-BLOCK-BEGIN
    kernel_flipped = kernel[::-1, ::-1]
    return cross_correlation_2d(img, kernel_flipped)
    # TODO-BLOCK-END

def gaussian_blur_kernel_2d(sigma, height, width):
    '''Return a Gaussian blur kernel of the given dimensions and with the given
    sigma. Note that width and height are different.

    Input:
        sigma:  The parameter that controls the radius of the Gaussian blur.
                Note that, in our case, it is a circular Gaussian (symmetric
                across height and width).
        width:  The width of the kernel.
        height: The height of the kernel.

    Output:
        Return a kernel of dimensions height x width such that convolving it
        with an image results in a Gaussian-blurred image.
    '''
    # TODO-BLOCK-BEGIN

    # Build a matrix of height and width
    kernel = np.zeros((height, width), dtype=np.float32)

    # Center coordinates
    center_y = height // 2
    center_x = width // 2

    # Compute each cell with the gausian formula for the given sigma, x, y
    for y in range(height):
        for x in range(width):
            exponent = -((x - center_x) ** 2 + (y - center_y) ** 2) / (2 * sigma ** 2)
            kernel[y, x] = (1 / (2 * np.pi * sigma ** 2)) * np.exp(exponent)
    # Normalize the kernel so that the sum is 1
    kernel /= np.sum(kernel)
    return kernel

    # TODO-BLOCK-END

def low_pass(img, sigma, size):
    '''Filter the image as if its filtered with a low pass filter of the given
    sigma and a square kernel of the given size. A low pass filter supresses
    the higher frequency components (finer details) of the image.

    Output:
        Return an image of the same dimensions as the input image (same width,
        height and the number of color channels)
    '''
    # TODO-BLOCK-BEGIN

    kernel = gaussian_blur_kernel_2d(sigma, size, size)
    return convolve_2d(img, kernel)

    # TODO-BLOCK-END

def high_pass(img, sigma, size):
    '''Filter the image as if its filtered with a high pass filter of the given
    sigma and a square kernel of the given size. A high pass filter suppresses
    the lower frequency components (coarse details) of the image.

    Output:
        Return an image of the same dimensions as the input image (same width,
        height and the number of color channels)
    '''
    # TODO-BLOCK-BEGIN
    
    low_passed = low_pass(img, sigma, size)
    return img - low_passed

    # TODO-BLOCK-END

def create_hybrid_image(img1, img2, sigma1, size1, high_low1, sigma2, size2,
        high_low2, mixin_ratio, scale_factor):
    '''This function adds two images to create a hybrid image, based on
    parameters specified by the user.'''
    high_low1 = high_low1.lower()
    high_low2 = high_low2.lower()

    if img1.dtype == np.uint8:
        img1 = img1.astype(np.float32) / 255.0
        img2 = img2.astype(np.float32) / 255.0

    if high_low1 == 'low':
        img1 = low_pass(img1, sigma1, size1)
    else:
        img1 = high_pass(img1, sigma1, size1)

    if high_low2 == 'low':
        img2 = low_pass(img2, sigma2, size2)
    else:
        img2 = high_pass(img2, sigma2, size2)

    img1 *=  (1 - mixin_ratio)
    img2 *= mixin_ratio
    hybrid_img = (img1 + img2) * scale_factor
    return (hybrid_img * 255).clip(0, 255).astype(np.uint8)

