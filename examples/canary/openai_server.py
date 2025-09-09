import argparse
import json
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from string import punctuation

import librosa
import numpy
import numpy as np
import tensorrt as trt
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from utils import (N_SAMPLES, MelFilterBankFeats, pad_or_trim,
                   store_transcripts, write_error_stats)

import tensorrt_llm
import tensorrt_llm.logger as logger
from tensorrt_llm._utils import str_dtype_to_torch, trt_dtype_to_torch
from tensorrt_llm.bindings import KVCacheType
from tensorrt_llm.runtime import (PYTHON_BINDINGS, ModelConfig, ModelRunnerCpp,
                                  SamplingConfig)
from tensorrt_llm.runtime.session import Session, TensorInfo

from run import CanaryTokenizer, CanaryEncoder, CanaryDecoding, remove_tensor_padding, unpack_tensors

from flask import Flask, request, jsonify


def read_config(component, engine_dir):
    config_path = os.path.join(engine_dir, component, 'config.json')
    with open(config_path, 'r') as f:
        config = json.load(f)
    model_config = OrderedDict()
    if 'pretrained_config' in config:
        model_config.update(config['pretrained_config'])
    model_config.update(config['build_config'])
    return model_config


if PYTHON_BINDINGS:
    pass

class CanaryTRTLLM(object):

    def __init__(self,
                 engine_dir,
                 debug_mode=False,
                 device="cuda:0",
                 batch_size=8,
                 num_beams=1,
                 use_py_session=False):

        self.device = device
        world_size = 1
        runtime_rank = tensorrt_llm.mpi_rank()
        runtime_mapping = tensorrt_llm.Mapping(world_size, runtime_rank)
        torch.cuda.set_device(runtime_rank % runtime_mapping.gpus_per_node)
        engine_dir = Path(engine_dir)
        read_config('decoder', engine_dir)
        with open(os.path.join(engine_dir, 'preprocessor/config.json')) as f:
            preprocessor_config = json.load(f)

        self.decoder_config = read_config('decoder', engine_dir)
        self.max_seq_len = self.decoder_config['max_seq_len']
        self.max_input_len = self.decoder_config['max_input_len']
        self.max_batch_size = self.decoder_config['max_batch_size']

        self.num_feats = preprocessor_config['features']
        self.n_fft = preprocessor_config['n_fft']
        mel_basis_file = engine_dir / "preprocessor/mel_basis.pt"
        self.mel_basis = torch.load(mel_basis_file,
                                    weights_only=True,
                                    map_location=torch.device(self.device))

        window_size = preprocessor_config.get('window_size', 0.025)
        window_stride = preprocessor_config.get('window_stride', 0.010)
        window_type = preprocessor_config.get('window', 'hann')
        preemp = preprocessor_config.get('preemp', False)
        sample_rate = preprocessor_config.get('sample_rate', 16000)

        self.preprocessor = MelFilterBankFeats(self.mel_basis,
                                               window_size=window_size,
                                               window_stride=window_stride,
                                               window_type=window_type,
                                               fs=sample_rate,
                                               preemp=preemp)
        self.tokenizer = CanaryTokenizer(engine_dir)
        self.encoder = CanaryEncoder(engine_dir)
        self.decoder = CanaryDecoding(engine_dir,
                                      runtime_mapping,
                                      tokenizer=self.tokenizer,
                                      debug_mode=debug_mode,
                                      device=self.device,
                                      use_py_session=use_py_session)

        self.use_py_session = use_py_session

    def process_batch(
        self,
        audio,
        audio_input_lengths,
        text_prefix=None,
        num_beams=1,
        max_new_tokens=None,
        prompts_cfg=None,
    ):
        batch_size = len(audio_input_lengths)
        if prompts_cfg is None:
            if text_prefix is None:
                text_prefix = self.tokenizer.default_prompt

            prompt_id = self.tokenizer.encode(text_prefix)
            prompt_id = torch.tensor(prompt_id)
            decoder_input_ids = prompt_id.repeat(batch_size, 1)
        else:
            prompt_ids = []
            for cfg in prompts_cfg:
                prompt_id = self.tokenizer.get_prompt_ids_from_cfg(cfg)
                prompt_ids.append(torch.tensor(prompt_id))
            decoder_input_ids = torch.nn.utils.rnn.pad_sequence(
                prompt_ids,
                batch_first=True,
                padding_value=self.tokenizer.pad_id).to(self.device)

        stream = torch.cuda.current_stream('cuda')

        if max_new_tokens is None:
            max_new_tokens = self.max_seq_len

        mel, mel_input_lengths = self.preprocessor.get_feats(
            audio, audio_input_lengths)

        encoder_output, encoder_output_lengths = self.encoder.infer(
            mel, mel_input_lengths, stream)
        output_ids = self.decoder.generate(decoder_input_ids,
                                           encoder_output,
                                           encoder_output_lengths,
                                           max_new_tokens=max_new_tokens,
                                           num_beams=num_beams)

        print(f"DEBUG: Raw output IDs from model: {output_ids}")

        texts = []
        for i in range(len(output_ids)):
            text = self.tokenizer.decode(output_ids[i][0]).strip()
            text = text.lstrip(punctuation)
            texts.append(text)
        return texts

app = Flask(__name__)

@app.route('/v1/audio/transcriptions', methods=['POST'])
def transcribe():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        # Save the file to a temporary location
        filepath = os.path.join('./uploads', file.filename)
        file.save(filepath)

        # Process the audio file
        waveform, sample_rate = librosa.load(filepath, sr=16000)
        waveform = torch.from_numpy(waveform).to(dtype=torch.float32, device="cuda:0")
        predictions = model.process_batch([waveform], [len(waveform)])
        prediction = predictions[0]
        prediction = re.sub(r'<\|.*?\|>', '', prediction)

        return jsonify({'text': prediction})

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine_dir', type=str, default='canary')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--host', type=str, default='127.0.0.1')
    args = parser.parse_args()

    model = CanaryTRTLLM(args.engine_dir)

    app.run(host=args.host, port=args.port)
