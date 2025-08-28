# Video Attention Detector

A modern Flask web application for analyzing attention levels in videos using AI-powered face detection and classification.

## Features
- Upload videos in various formats (MP4, AVI, MOV, MKV, WMV, FLV, WEBM)
- Extracts frames from videos and detects faces using OpenCV
- Classifies attention level of detected faces using a deep learning model (VGG19/ResNet18)
- Visualizes attention scores and statistics with beautiful UI and charts
- Frame-by-frame analysis with per-frame attention scores
- Animated, responsive, and modern user interface
- Supports deletion of uploaded videos and results

## Demo
![Demo Screenshot](static/demo-screenshot.png) <!-- Add a screenshot if available -->

## Requirements
- Python 3.7+
- pip
- [See `requirements.txt` for Python dependencies](requirements.txt)
- OpenCV, Flask, NumPy, Werkzeug, etc.

## Setup Instructions

1. **Clone the repository**
   ```sh
   git clone <your-repo-url>
   cd attention_detector
   ```

2. **Install dependencies**
   ```sh
   pip install -r requirements.txt
   ```

3. **Download/Place Model Weights**
   - Place your model weights (e.g., `HL_vgg19_model.pth`) in the `Model/` directory.
   - If you do not have the model, the app will use a dummy classifier.

4. **Run the application**
   ```sh
   python app.py
   ```
   The app will be available at [http://localhost:5000](http://localhost:5000)

5. **Upload and Analyze Videos**
   - Use the web interface to upload a video.
   - Click "Process Video" to analyze attention frame-by-frame.
   - View results, charts, and download or delete as needed.

## Project Structure
```
attention_detector/
├── app.py                # Main Flask app
├── attention_model.py    # Model loading and prediction logic
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html        # Main HTML template
├── static/
│   └── modern-ui.css     # CSS styles
├── Model/                # Model weights (not tracked in git)
├── uploads/              # Uploaded videos (not tracked in git)
├── frames/               # Extracted frames (not tracked in git)
├── results/              # JSON results (not tracked in git)
└── ...
```

## Notes
- **Large files**: Videos, model weights, and extracted frames are not tracked by git. See `.gitignore`.
- **Model**: For best results, use a trained model in `Model/`. Otherwise, the app will use random predictions.
- **Customization**: You can adjust frame extraction rate, face detection parameters, and UI in the code.

## Contributing
1. Fork the repository
2. Create a new branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Create a Pull Request

## License
[MIT License](LICENSE)

## Acknowledgements
- [Flask](https://flask.palletsprojects.com/)
- [OpenCV](https://opencv.org/)
- [Chart.js](https://www.chartjs.org/)
- [Font Awesome](https://fontawesome.com/)
- UI inspired by modern dashboard designs
