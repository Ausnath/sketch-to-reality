from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from django.conf import settings
import cv2
import numpy as np
from PIL import Image
import os

def sketch_to_reality(image_path, style):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (512, 512))

    if style == 'pencil':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        result = cv2.divide(gray, cv2.bitwise_not(blur), scale=256)
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    elif style == 'cartoon':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.medianBlur(gray, 7)
        edges = cv2.adaptiveThreshold(blur, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(img, 9, 300, 300)
        result = cv2.bitwise_and(color, color, mask=edges)

    elif style == 'oil':
        result = cv2.stylization(img, sigma_s=100, sigma_r=0.45)

    elif style == 'watercolor':
        result = cv2.stylization(img, sigma_s=60, sigma_r=0.6)

    elif style == 'hdr':
        result = cv2.detailEnhance(img, sigma_s=12, sigma_r=0.15)

    elif style == 'edges':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        result = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    else:
        result = img

    return result

def index(request):
    context = {}

    if request.method == 'POST' and request.FILES.get('sketch'):
        uploaded_file = request.FILES['sketch']
        fs = FileSystemStorage()
        filename = fs.save(uploaded_file.name, uploaded_file)
        file_path = fs.path(filename)
        file_url = fs.url(filename)

        style = request.POST.get('style', 'cartoon')

        try:
            result = sketch_to_reality(file_path, style)

            generated_filename = f'generated_{style}_{filename}'
            generated_path = os.path.join(settings.MEDIA_ROOT, generated_filename)

            cv2.imwrite(generated_path, result)

            context = {
                'sketch_url': file_url,
                'generated_url': settings.MEDIA_URL + generated_filename,
                'style': style.upper(),
                'success': True
            }

        except Exception as e:
            context = {'error': f'Error: {str(e)}'}

    return render(request, 'index.html', context)