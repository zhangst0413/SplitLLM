## 文本分类

模型训练：

```py
# uv 环境下可运行如下命令下载模型：
# uv run modelscope download --model pengzhendong/chinese-lert-base --local_dir models/chinese-lert-base

import evaluate
import numpy as np
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
from transformers import DataCollatorWithPadding
from transformers import TrainingArguments, Trainer

EPOCHS = 5  # 模型学习训练集的轮次
BATCH_SIZE = 4  # 模型并行学习的样本数量
LABEL_HEADER = "sentiment"  # 标签的表头名
TEXT_HEADER = "text_a"  # 文本句子的表头名
PRETRAINED_MODEL_NAME_OR_PATH = "../../models/chinese-lert-base"  # 预训练模型路径
CSV_PATH = "../../datasets/label_studio文本分类数据集.csv"  # label-studio标注的文本分类数据集路径
OUPUT_CHECKPOINT_PATH = (
    "../../models/text_classification_checkpoint"  # 训练过程中产生的模型文件
)
OUTPUT_MODEL_PATH = "../../models/text_classification_model"  # 微调后的文本分类模型路径
VAL_SIZE = 0.1  # 验证集的占比
MAX_LENGTH = 256  # 输入文本的token长度，lert模型最大只能是512
ACCURACY_PATH = "../../common/accuracy.py"  # 评估脚本本地路径

# 从本地加载数据集
dataset = load_dataset("csv", data_files=CSV_PATH)
dataset = dataset.select_columns([LABEL_HEADER, TEXT_HEADER])
dataset = dataset.rename_column(LABEL_HEADER, "label")
dataset = dataset.rename_column(TEXT_HEADER, "text")
print(dataset)

# 获取标签和数字的映射关系
labels = dataset["train"]["label"]
id2label = {}
label2id = {}
unique_labels = set(labels)
num_labels = len(unique_labels)
for index, label in enumerate(unique_labels):
    id2label[index] = label
    label2id[label] = index
print("文本分类映射关系：", label2id)

# 将中文标签转换为数字
dataset = dataset.map(
    lambda str_value: {"label": label2id[str_value]}, input_columns="label"
)

# 拆分训练集和验证集
splits = dataset["train"].train_test_split(test_size=VAL_SIZE)

# 加载文本转数字工具
tokenizer = AutoTokenizer.from_pretrained(
    PRETRAINED_MODEL_NAME_OR_PATH,
    use_fast=True,
    max_length=MAX_LENGTH,
    truncation=True,
    padding="max_length",
)


# 定义文本转数字的函数，其中设置了过长文本的截断
def preprocess_function(examples):
    return tokenizer(examples["text"])


tokenized_imdb = splits.map(preprocess_function, batched=True)

# 设置短文本动态填充的参数
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

accuracy = evaluate.load(ACCURACY_PATH)


# 定义评估模型的函数
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return accuracy.compute(predictions=predictions, references=labels)


# 加载预训练模型，将其应用文本分类任务
model = AutoModelForSequenceClassification.from_pretrained(
    PRETRAINED_MODEL_NAME_OR_PATH,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
)

# 使得模型的tensor连续，避免报错
for param in model.parameters():
    param.data = param.data.contiguous()

# 定义模型训练参数
training_args = TrainingArguments(
    output_dir=OUPUT_CHECKPOINT_PATH,
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    save_total_limit=1,
    fp16=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_imdb["train"],
    eval_dataset=tokenized_imdb["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
model.save_pretrained(OUTPUT_MODEL_PATH)
tokenizer.save_pretrained(OUTPUT_MODEL_PATH)
```

模型推理：

```py
from transformers import pipeline


model = AutoModelForSequenceClassification.from_pretrained(
    OUTPUT_MODEL_PATH,
    low_cpu_mem_usage=True,
    attn_implementation="sdpa",
    device_map="cpu",
)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(
    OUTPUT_MODEL_PATH,
    use_fast=True,
    max_length=MAX_LENGTH,
    truncation=True,
    padding="max_length",
)
classifier = pipeline(
    task="text-classification", model=model, tokenizer=tokenizer, batch_size=16
)

text_list = ["猩红女巫美哭了，为何要弄我大快银 嘤嘤嘤"]
print(classifier(text_list))
```

## 实体识别

模型训练：

```py
# uv 环境下可运行如下命令下载模型：
# uv run modelscope download --model pengzhendong/chinese-lert-base --local_dir models/chinese-lert-base

import datasets
import evaluate
import numpy as np
import pandas as pd
from transformers import AutoModelForTokenClassification
from transformers import AutoTokenizer
from transformers import DataCollatorForTokenClassification
from transformers import TrainingArguments, Trainer

EPOCHS = 10  # 模型学习训练集的轮次
BATCH_SIZE = 4  # 模型并行学习的样本数量
PRETRAINED_MODEL_NAME_OR_PATH = "../../models/chinese-lert-base"  # 预训练模型路径
CSV_PATH = "../../datasets/label_studio实体识别数据集.csv"  # label-studio标注的实体识别数据集路径
OUPUT_CHECKPOINT_PATH = (
    "../../models/token_classification_checkpoint"  # 训练过程中产生的模型文件
)
OUTPUT_MODEL_PATH = (
    "../../models/token_classification_model"  # 微调后的文本分类模型路径
)
VAL_SIZE = 0.1  # 验证集的占比
MAX_LENGTH = 256  # 输入文本的token长度，lert模型最大只能是512
SEQEVAL_PATH = "../../common/seqeval.py"  # 评估脚本本地路径

# 读取从label-stuido打标好的序列标注文件
data = pd.read_csv(CSV_PATH)

# 数据处理和转换
formatted_data = []
label_set = set()  # 用集合存储标签，用于获取标签和数字的映射关系
for idx, row in data.iterrows():
    tokens = list(row["text"])  # 将文本拆分为单词列表
    ner_tags = ["O"] * len(tokens)  # 初始化标签列表，默认为非实体('0')
    if isinstance(row["label"], str):
        entities = eval(row["label"])  # 提取实体注释
        for entity in entities:
            start = entity["start"]
            end = entity["end"]
            label = entity["labels"][0]
            label_set.add(label)
            ner_tags[start] = f"B-{label}"  # 实体开头位置标记为'B-实体类别'
            for i in range(start + 1, end):
                ner_tags[i] = f"I-{label}"  # 实体内部位置标记为'I-实体类别'
    formatted_data.append({"id": str(idx), "tokens": tokens, "ner_tags": ner_tags})

# 获取标签和数字的映射关系
label_name_list = ["O"]
for label_name in label_set:
    start_label_name = f"B-{label_name}"
    end_label_name = f"I-{label_name}"
    label_name_list.append(start_label_name)
    label_name_list.append(end_label_name)
label2id = {}
id2label = {}
for i, category in enumerate(label_name_list):
    label2id[category] = i
    id2label[i] = category

print("标签映射关系：", label2id)

# 将中文标签转换为数字
id_list = []
tokens_nested_list = []
ner_tags_nested_list = []
for item in formatted_data:
    id_list.append(item["id"])
    tokens_nested_list.append(item["tokens"])
    ner_tags_list = [label2id[str_label] for str_label in item["ner_tags"]]
    ner_tags_nested_list.append(ner_tags_list)

# 将数据转换为datasets.Dataset对象
data_dict = {
    "id": id_list,
    "tokens": tokens_nested_list,
    "ner_tags": ner_tags_nested_list,
}

dataset = datasets.Dataset.from_dict(data_dict)

# 使用 train_test_split 函数来拆分数据集
split_data = dataset.train_test_split(test_size=VAL_SIZE)
print(split_data)

tokenizer = AutoTokenizer.from_pretrained(
    PRETRAINED_MODEL_NAME_OR_PATH,
    use_fast=True,
    truncation=True,
    model_max_length=MAX_LENGTH,
    padding="max_length",
)


def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
    )

    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(
            batch_index=i
        )  # 将标记映射到它们各自的单词。
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:  # 将特殊字符设置为 -100。
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:  # 仅标记给定单词的第一个标记。
                label_ids.append(label[word_idx])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs


tokenized_wnut = split_data.map(tokenize_and_align_labels, batched=True)

seqeval = evaluate.load(SEQEVAL_PATH)


def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [label_name_list[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [label_name_list[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    results = seqeval.compute(predictions=true_predictions, references=true_labels)
    return {
        "accuracy": results["overall_accuracy"],
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
    }


model = AutoModelForTokenClassification.from_pretrained(
    PRETRAINED_MODEL_NAME_OR_PATH,
    num_labels=len(label_name_list),
    id2label=id2label,
    label2id=label2id,
)

# 使得模型的tensor连续，避免报错
for param in model.parameters():
    param.data = param.data.contiguous()

training_args = TrainingArguments(
    output_dir=OUPUT_CHECKPOINT_PATH,
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    save_total_limit=1,
    fp16=True,
)

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_wnut["train"],
    eval_dataset=tokenized_wnut["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
model.save_pretrained(OUTPUT_MODEL_PATH)
tokenizer.save_pretrained(OUTPUT_MODEL_PATH)
```

模型推理：

```py
from transformers import pipeline

model = AutoModelForTokenClassification.from_pretrained(
    OUTPUT_MODEL_PATH,
    low_cpu_mem_usage=True,
    attn_implementation="sdpa",
    device_map="cpu",
)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(
    OUTPUT_MODEL_PATH,
    use_fast=True,
    model_max_length=MAX_LENGTH,
    truncation=True,
    padding="max_length",
)
ner = pipeline(
    task="ner",
    model=model,
    tokenizer=tokenizer,
    batch_size=16,
    aggregation_strategy="simple",
)

text_list = ["猩红女巫太好看啦！钢铁侠也不赖"]
print(ner(text_list))
```

## 文本表征

```py
# uv 环境下可运行如下命令下载模型：
# uv run modelscope download --model BAAI/bge-m3 --local_dir models/bge-m3

from sentence_transformers import SentenceTransformer

sentences_1 = ["今天天气真不错"]
sentences_2 = ["今天天气晴朗"]
model = SentenceTransformer("../../models/bge-m3")
embeddings_1 = model.encode(sentences_1, normalize_embeddings=True)
embeddings_2 = model.encode(sentences_2, normalize_embeddings=True)

similarity = embeddings_1 @ embeddings_2.T
print(similarity)
```

## 端到端文本生成

模型训练：

```py
# uv 环境下可运行如下命令下载模型：
# uv run modelscope download --model langboat/mengzi-t5-base --local_dir models/mengzi-t5-base

import evaluate
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers import DataCollatorForSeq2Seq
from transformers import AutoModelForSeq2SeqLM, Seq2SeqTrainingArguments, Seq2SeqTrainer

EPOCHS = 10  # 模型学习训练集的轮次
BATCH_SIZE = 4  # 模型并行学习的样本数量
INPUT_HEADER = "text_a"  # 模型输入的表头名
OUTPUT_HEADER = "sentiment"  # 模型输出的表头名
PRETRAINED_MODEL_NAME_OR_PATH = "../../models/mengzi-t5-base"  # 预训练模型路径
CSV_PATH = "../../datasets/label_studio文本分类数据集.csv"
OUPUT_CHECKPOINT_PATH = (
    "../../models/text2text_generation_checkpoint"  # 训练过程中产生的模型文件
)
OUTPUT_MODEL_PATH = (
    "../../models/text2text_generation_model"  # 微调后的文本分类模型路径
)
VAL_SIZE = 0.1  # 验证集的占比
MAX_LENGTH = 256  # 输入文本的token长度，lert模型最大只能是512
MAX_NEW_TOKENS = 8  # 模型输出文本的最大长度，最大可设置为512
ROUGE_PATH = "../../common/rouge.py"  # 评估脚本本地路径

# 从本地加载数据集
dataset = load_dataset("csv", data_files=CSV_PATH)
dataset = dataset.select_columns([INPUT_HEADER, OUTPUT_HEADER])
dataset = dataset["train"].train_test_split(test_size=VAL_SIZE)

tokenizer = AutoTokenizer.from_pretrained(
    PRETRAINED_MODEL_NAME_OR_PATH,
    max_length=MAX_LENGTH,
    truncation=True,
    padding="max_length",
)


def preprocess_function(examples):
    model_inputs = tokenizer(examples[INPUT_HEADER])

    labels = tokenizer(text_target=examples[OUTPUT_HEADER])

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


tokenized_billsum = dataset.map(preprocess_function, batched=True)

rouge = evaluate.load(ROUGE_PATH)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    result = rouge.compute(
        predictions=decoded_preds, references=decoded_labels, use_stemmer=True
    )

    prediction_lens = [
        np.count_nonzero(pred != tokenizer.pad_token_id) for pred in predictions
    ]
    result["gen_len"] = np.mean(prediction_lens)

    return {k: round(v, 4) for k, v in result.items()}


model = AutoModelForSeq2SeqLM.from_pretrained(PRETRAINED_MODEL_NAME_OR_PATH)

training_args = Seq2SeqTrainingArguments(
    output_dir=OUPUT_CHECKPOINT_PATH,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    weight_decay=0.01,
    save_total_limit=1,
    num_train_epochs=EPOCHS,
    predict_with_generate=True,
    generation_max_length=MAX_NEW_TOKENS,
    load_best_model_at_end=True,
    fp16=True,
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer, model=PRETRAINED_MODEL_NAME_OR_PATH
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_billsum["train"],
    eval_dataset=tokenized_billsum["test"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
model.save_pretrained(OUTPUT_MODEL_PATH)
tokenizer.save_pretrained(OUTPUT_MODEL_PATH)
```

模型推理：

```py
from transformers import pipeline

tokenizer = AutoTokenizer.from_pretrained(
    OUTPUT_MODEL_PATH,
    truncation=True,
    max_length=MAX_LENGTH,
    padding="max_length",
    use_fast=True,
)
model = AutoModelForSeq2SeqLM.from_pretrained(
    OUTPUT_MODEL_PATH,
    low_cpu_mem_usage=True,
    device_map="cpu",
)
model.eval()
text2text = pipeline(
    "text2text-generation", tokenizer=tokenizer, model=model, batch_size=16
)
```

## 语音识别

```py
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

model_dir = "iic/SenseVoiceSmall"

model = AutoModel(
    model=model_dir,
    vad_model="fsmn-vad",
    vad_kwargs={"max_single_segment_time": 30000},
    device="cpu",  # "cpu", "cuda:0"
)

res = model.generate(
    input=f"{model.model_path}/example/zh.mp3",
    cache={},
    language="auto",
    use_itn=True,
    batch_size_s=60,
    merge_vad=True,
    merge_length_s=15,
)
text = rich_transcription_postprocess(res[0]["text"])
```

## 翻译

```py
# uv 环境下可运行如下命令下载模型：
# uv run modelscope download --model aiyueqi/alirezamsh_small100 --local_dir models/small100

from transformers import M2M100ForConditionalGeneration
from tokenization_small100 import SMALL100Tokenizer

model = M2M100ForConditionalGeneration.from_pretrained("../../models/small100")
tokenizer = SMALL100Tokenizer.from_pretrained("../../models/small100")

src_text = "生活就像一盒巧克力。"
tokenizer.tgt_lang = "en"
encoded_zh = tokenizer(src_text, return_tensors="pt")
generated_tokens = model.generate(**encoded_zh)
en_text = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

print(en_text)
```

## 图像分类

模型训练：

```py
# uv 环境下可运行如下命令下载模型：
# uv run modelscope download --model tiansz/dinov2-base --local_dir models/dinov2-base

import evaluate
import numpy as np
from datasets import load_dataset
from transformers import AutoImageProcessor
from transformers import DefaultDataCollator
from torchvision.transforms import RandomResizedCrop, Compose, Normalize, ToTensor
from transformers import AutoModelForImageClassification, TrainingArguments, Trainer

EPOCHS = 5  # 模型学习训练集的轮次
BATCH_SIZE = 4  # 模型并行学习的样本数量
PRETRAINED_MODEL_NAME_OR_PATH = "../../models/dinov2-base"  # 预训练模型路径
IMADE_PATH = "../../datasets/图像分类数据集"  # 图像训练集路径
OUPUT_CHECKPOINT_PATH = (
    "../../models/image_classification_checkpoint"  # 训练过程中产生的模型文件
)
OUTPUT_MODEL_PATH = (
    "../../models/image_classification_model"  # 微调后的文本分类模型路径
)
VAL_SIZE = 0.2  # 验证集的占比
ACCURACY_PATH = "../../common/accuracy.py"  # 评估脚本本地路径

img_dataset = load_dataset("imagefolder", data_dir=IMADE_PATH)
img_dataset = img_dataset["train"].train_test_split(test_size=VAL_SIZE)
print(img_dataset)

labels = img_dataset["train"].features["label"].names
label2id, id2label = dict(), dict()
for i, label in enumerate(labels):
    label2id[label] = str(i)
    id2label[str(i)] = label

print("标签映射关系：", label2id)

image_processor = AutoImageProcessor.from_pretrained(PRETRAINED_MODEL_NAME_OR_PATH)
normalize = Normalize(mean=image_processor.image_mean, std=image_processor.image_std)
size = (
    image_processor.size["shortest_edge"]
    if "shortest_edge" in image_processor.size
    else (image_processor.size["height"], image_processor.size["width"])
)
_transforms = Compose([RandomResizedCrop(size), ToTensor(), normalize])


def transforms(examples):
    examples["pixel_values"] = [
        _transforms(img.convert("RGB")) for img in examples["image"]
    ]
    del examples["image"]
    return examples


img_dataset = img_dataset.with_transform(transforms)

accuracy = evaluate.load(ACCURACY_PATH)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return accuracy.compute(predictions=predictions, references=labels)


model = AutoModelForImageClassification.from_pretrained(
    PRETRAINED_MODEL_NAME_OR_PATH,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id,
)

training_args = TrainingArguments(
    output_dir=OUPUT_CHECKPOINT_PATH,
    remove_unused_columns=False,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=4,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    warmup_ratio=0.1,
    load_best_model_at_end=True,
    save_total_limit=1,
    fp16=True,
)

data_collator = DefaultDataCollator()

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=img_dataset["train"],
    eval_dataset=img_dataset["test"],
    processing_class=image_processor,
    compute_metrics=compute_metrics,
)

trainer.train()
model.save_pretrained(OUTPUT_MODEL_PATH)
image_processor.save_pretrained(OUTPUT_MODEL_PATH)
```

模型推理：

```py
from transformers import pipeline

clf = pipeline("image-classification", model=OUTPUT_MODEL_PATH)

print(clf("../../images/猫(测试用).jpg"))
```

## 视频分类

模型训练：

```py
# pytorchvideo需要修改依赖，导航到此路径： .venv\Lib\site-packages\pytorchvideo\transforms\augmentations.py
# 然后修改第9行代码 "import torchvision.transforms.functional_tensor as F_t"  为：
# "import torchvision.transforms._functional_tensor as F_t"   新增了 _ 符号

# 下载视频预训练模型：uv run modelscope download --model tiansz/videomae-base --local_dir models/videomae-base

# 训练集链接：https://hf-mirror.com/datasets/sayakpaul/ucf101-subset/blob/main/UCF101_subset.tar.gz

import os
import pathlib
import evaluate
import numpy as np
import pytorchvideo.data
import torch
from pytorchvideo.transforms import (
    ApplyTransformToKey,
    Normalize,
    RandomShortSideScale,
    UniformTemporalSubsample,
)
from torchvision.transforms import (
    Compose,
    Lambda,
    RandomCrop,
    RandomHorizontalFlip,
    Resize,
)
from transformers import TrainingArguments, Trainer
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification

EPOCHS = 10  # 模型学习训练集的轮次
BATCH_SIZE = 2  # 模型并行学习的样本数量
PRETRAINED_MODEL_NAME_OR_PATH = "../../models/videomae-base"  # 预训练模型路径
VIDEO_PATH = "../../datasets/UCF101_subset"  # 图像训练集路径
OUPUT_CHECKPOINT_PATH = (
    "../../models/video_classification_checkpoint"  # 训练过程中产生的模型文件
)
OUTPUT_MODEL_PATH = (
    "../../models/video_classification_model"  # 微调后的文本分类模型路径
)
ACCURACY_PATH = "../../common/accuracy.py"  # 评估脚本本地路径
VIDEO_TYPE = "avi"

dataset_root_path = pathlib.Path(VIDEO_PATH)

train_video_file_paths = list(dataset_root_path.glob(f"train/*/*.{VIDEO_TYPE}"))
val_video_file_paths = list(dataset_root_path.glob(f"val/*/*.{VIDEO_TYPE}"))
test_video_file_paths = list(dataset_root_path.glob(f"test/*/*.{VIDEO_TYPE}"))
print("训练集视频数量：", len(train_video_file_paths))
print("验证集视频数量：", len(val_video_file_paths))
print("测试集视频数量：", len(test_video_file_paths))
# 获取指定目录下所有视频文件的路径
all_video_file_paths = (
    train_video_file_paths + val_video_file_paths + test_video_file_paths
)

# 每个类别标签映射到一个唯一的整数标识符
cur_sep = os.path.sep
class_labels = sorted({str(path).split(cur_sep)[5] for path in all_video_file_paths})
label2id = {label: i for i, label in enumerate(class_labels)}
id2label = {i: label for label, i in label2id.items()}
print("视频标签映射关系：", label2id)

# 处理视频数据的图像处理器
image_processor = VideoMAEImageProcessor.from_pretrained(PRETRAINED_MODEL_NAME_OR_PATH)

# 加载预训练模型用于视频分类任务
model = VideoMAEForVideoClassification.from_pretrained(
    PRETRAINED_MODEL_NAME_OR_PATH,
    label2id=label2id,
    id2label=id2label,
    ignore_mismatched_sizes=True,
)

# 获取图像的均值和标准差
mean = image_processor.image_mean
std = image_processor.image_std

# 确定图像的目标尺寸
if "shortest_edge" in image_processor.size:
    height = width = image_processor.size["shortest_edge"]
else:
    height = image_processor.size["height"]
    width = image_processor.size["width"]
resize_to = (height, width)

# 频帧的采样方式、数据增强变换等。并且验证集不进行数据增强，更好地模拟模型在实际使用中的情况
num_frames_to_sample = model.config.num_frames
sample_rate = 4
fps = 30
clip_duration = num_frames_to_sample * sample_rate / fps
train_transform = Compose(
    [
        ApplyTransformToKey(
            key="video",
            transform=Compose(
                [
                    UniformTemporalSubsample(num_frames_to_sample),
                    Lambda(lambda x: x / 255.0),
                    Normalize(mean, std),
                    RandomShortSideScale(min_size=256, max_size=320),
                    RandomCrop(resize_to),
                    RandomHorizontalFlip(p=0.5),
                ]
            ),
        ),
    ]
)
train_dataset = pytorchvideo.data.Ucf101(
    data_path=os.path.join(dataset_root_path, "train"),
    clip_sampler=pytorchvideo.data.make_clip_sampler("random", clip_duration),
    decode_audio=False,
    transform=train_transform,
)

val_transform = Compose(
    [
        ApplyTransformToKey(
            key="video",
            transform=Compose(
                [
                    UniformTemporalSubsample(num_frames_to_sample),
                    Lambda(lambda x: x / 255.0),
                    Normalize(mean, std),
                    Resize(resize_to),
                ]
            ),
        ),
    ]
)
val_dataset = pytorchvideo.data.Ucf101(
    data_path=os.path.join(dataset_root_path, "val"),
    clip_sampler=pytorchvideo.data.make_clip_sampler("uniform", clip_duration),
    decode_audio=False,
    transform=val_transform,
)

args = TrainingArguments(
    OUPUT_CHECKPOINT_PATH,
    remove_unused_columns=False,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    warmup_ratio=0.1,
    load_best_model_at_end=True,
    save_total_limit=1,
    fp16=True,
    max_steps=(train_dataset.num_videos // BATCH_SIZE) * EPOCHS,
)

metric = evaluate.load(ACCURACY_PATH)


def compute_metrics(eval_pred):
    predictions = np.argmax(eval_pred.predictions, axis=1)
    return metric.compute(predictions=predictions, references=eval_pred.label_ids)


def collate_fn(examples):
    pixel_values = torch.stack(
        [example["video"].permute(1, 0, 2, 3) for example in examples]
    )
    labels = torch.tensor([example["label"] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}


trainer = Trainer(
    model,
    args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=image_processor,
    compute_metrics=compute_metrics,
    data_collator=collate_fn,
)

trainer.train()
model.save_pretrained(OUTPUT_MODEL_PATH)
image_processor.save_pretrained(OUTPUT_MODEL_PATH)
# 这里轮次显示很大，但没有问题，不必在意
```

模型推理：

```py
from transformers import pipeline

video_cls = pipeline(
    task="video-classification", model=OUTPUT_MODEL_PATH, use_fast=True
)

print(
    video_cls(
        "../../datasets/UCF101_subset/test/BaseballPitch/v_BaseballPitch_g24_c04.avi"
    )
)
```

## 零样本目标检测

```py
# 下载模型：https://docs.ultralytics.com/zh/models/yoloe/#predict-usage
# 选择 yoloe-26x-seg-pf.pt 无提示词版本

from ultralytics import YOLOE

# Initialize a YOLOE model
model = YOLOE("../../models/yoloe-26x-seg-pf.pt")

# Run prediction. No prompts required.
results = model.predict("../../images/猫(测试用).jpg")

# Show results
results[0].save("../../images/猫(测试用)目标检测.jpg")
```

## OCR

```py
from rapidocr import RapidOCR

engine = RapidOCR()

img_url = "../../images/general_ocr_002.png"
result = engine(img_url)
print(result)
```


## 图像embedding

```py
# uv 环境下可运行如下命令下载模型：
# uv run modelscope download --model tiansz/nomic-embed-vision-v1.5 --local_dir models/nomic-embed-vision-v1.5

import torch.nn.functional as F
from modelscope import AutoModel, AutoImageProcessor
from PIL import Image

processor = AutoImageProcessor.from_pretrained(
    "../../models/nomic-embed-vision-v1.5", use_fast=True
)
vision_model = AutoModel.from_pretrained(
    "../../models/nomic-embed-vision-v1.5", trust_remote_code=True
)

image = Image.open("../../images/猫(测试用).jpg")

inputs = processor(image, return_tensors="pt")

img_emb = vision_model(**inputs).last_hidden_state
img_embeddings = F.normalize(img_emb[:, 0], p=2, dim=1)
```

