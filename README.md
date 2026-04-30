# Multi-Modal Dialogue System

A research-ready multi-modal dialogue system that combines speech, vision, and text processing for intelligent conversational AI.

## Overview

This project implements a sophisticated multi-modal dialogue system that can:
- Process speech input using Wav2Vec2
- Analyze visual content using CLIP
- Generate contextual responses using BlenderBot
- Fuse multiple modalities through various attention mechanisms

## Features

- **Multi-Modal Processing**: Handles text, speech, and visual inputs simultaneously
- **Modern Architecture**: Built with PyTorch 2.x and Transformers
- **Flexible Fusion**: Supports early, late, and cross-attention fusion strategies
- **Comprehensive Evaluation**: Includes BLEU, ROUGE, BERTScore, and perplexity metrics
- **Interactive Demo**: Streamlit-based web interface for real-time interaction
- **Production Ready**: Clean code structure with type hints and documentation

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Multi-Modal-Dialogue-System.git
cd Multi-Modal-Dialogue-System
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the interactive demo:
```bash
streamlit run demo/streamlit_demo.py
```

### Training

1. Prepare your data in the following format:
```json
{
  "train": [
    {
      "id": "dialogue_001",
      "audio_path": "data/audio/sample_001.wav",
      "image_path": "data/images/sample_001.jpg", 
      "text": "Hello, how are you today?",
      "response": "I'm doing well, thank you for asking!",
      "context": "greeting"
    }
  ],
  "val": [...],
  "test": [...]
}
```

2. Train the model:
```bash
python scripts/train.py
```

3. Evaluate the trained model:
```bash
python scripts/evaluate.py
```

## Project Structure

```
├── src/                    # Source code
│   ├── data/              # Data processing
│   ├── models/            # Model architectures
│   ├── losses/            # Loss functions
│   ├── eval/              # Evaluation metrics
│   ├── viz/               # Visualization utilities
│   └── utils/             # Utility functions
├── configs/               # Configuration files
├── data/                  # Data directory
├── scripts/               # Training and evaluation scripts
├── notebooks/             # Jupyter notebooks
├── tests/                 # Unit tests
├── assets/                # Generated assets
├── demo/                  # Demo applications
└── checkpoints/           # Model checkpoints
```

## Model Architecture

The system consists of three main components:

### 1. Speech Encoder (Wav2Vec2)
- Processes raw audio input
- Extracts speech features using pre-trained Wav2Vec2
- Outputs contextualized audio embeddings

### 2. Vision Encoder (CLIP)
- Processes visual input using CLIP
- Extracts image features and embeddings
- Supports various image formats and sizes

### 3. Text Encoder (BlenderBot)
- Processes text input and generates responses
- Uses transformer-based architecture
- Supports conversational context

### 4. Multi-Modal Fusion
- **Early Fusion**: Concatenates features and projects to common space
- **Late Fusion**: Weighted combination of modality-specific features
- **Cross-Attention**: Attention-based fusion with learnable interactions

## Configuration

The system uses YAML configuration files for easy customization:

```yaml
model:
  speech_model_name: "facebook/wav2vec2-base-960h"
  vision_model_name: "openai/clip-vit-base-patch32"
  text_model_name: "facebook/blenderbot-400M-distill"
  fusion_type: "late"
  hidden_size: 768
  learning_rate: 1e-4
  batch_size: 16
```

## Evaluation Metrics

The system provides comprehensive evaluation using:

- **BLEU**: Measures n-gram overlap with reference responses
- **ROUGE**: Evaluates recall-oriented summaries
- **BERTScore**: Semantic similarity using BERT embeddings
- **Perplexity**: Measures model confidence
- **Accuracy**: Exact match accuracy

## Demo Interface

The interactive demo supports:

- **Text Input**: Direct text conversation
- **Audio Upload**: Speech-to-text processing
- **Image Upload**: Visual context understanding
- **Multi-Modal**: Combined text, speech, and visual inputs

## Safety and Limitations

### Safety Features
- Input validation and sanitization
- Content filtering for inappropriate responses
- Rate limiting for API endpoints
- Privacy protection for uploaded content

### Limitations
- Model may generate incorrect or biased responses
- Performance depends on input quality
- Limited to English language processing
- Requires significant computational resources

### Disclaimer
This is a research/educational project. The model may generate inappropriate, biased, or incorrect responses. Please use responsibly and do not rely on the system for critical applications.

## Development

### Code Quality
- Type hints throughout the codebase
- Comprehensive docstrings
- Automated formatting with Black and Ruff
- Unit tests for core functionality

### Contributing
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Citation

If you use this project in your research, please cite:

```bibtex
@software{multimodal_dialogue_system,
  title={Multi-Modal Dialogue System},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Multi-Modal-Dialogue-System}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Hugging Face for the Transformers library
- OpenAI for CLIP model
- Facebook for Wav2Vec2 and BlenderBot
- The open-source community for various tools and libraries

## Contact

For questions or support, please open an issue on GitHub or contact the maintainers.

---

**Note**: This project is for research and educational purposes. Please use responsibly and consider the ethical implications of AI systems.
# Multi-Modal-Dialogue-System
