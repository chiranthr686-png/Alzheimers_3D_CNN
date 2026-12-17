"""
3D Convolutional Neural Network (3D CNN) architecture for Alzheimer's Disease classification.

Uses volumetric 3D convolutions (Conv3D), 3D pooling (MaxPooling3D),
3D spatial dropout, and GlobalAveragePooling3D across 4 CDR severity classes.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, regularizers
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv3D,
    Dense,
    Dropout,
    GlobalAveragePooling3D,
    Input,
    MaxPooling3D,
    SpatialDropout3D,
)

from config import (
    DEFAULT_DROPOUT_RATE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_VOLUME_SHAPE,
    DEFAULT_WEIGHT_DECAY,
    NUM_CLASSES,
)


def conv3d_block(
    x: tf.Tensor,
    filters: int,
    weight_decay: float,
    spatial_dropout: float = 0.0,
    double_conv: bool = True,
    block_name: str = "block",
) -> tf.Tensor:
    """Apply 3D Convolution(s) -> BatchNorm -> ReLU -> MaxPooling3D -> SpatialDropout3D."""
    reg = regularizers.l2(weight_decay) if weight_decay > 0 else None

    x = Conv3D(
        filters=filters,
        kernel_size=(3, 3, 3),
        padding="same",
        use_bias=False,
        kernel_regularizer=reg,
        name=f"{block_name}_conv1",
    )(x)
    x = BatchNormalization(name=f"{block_name}_bn1")(x)
    x = Activation("relu", name=f"{block_name}_relu1")(x)

    if double_conv:
        x = Conv3D(
            filters=filters,
            kernel_size=(3, 3, 3),
            padding="same",
            use_bias=False,
            kernel_regularizer=reg,
            name=f"{block_name}_conv2",
        )(x)
        x = BatchNormalization(name=f"{block_name}_bn2")(x)
        x = Activation("relu", name=f"{block_name}_relu2")(x)

    x = MaxPooling3D(pool_size=(2, 2, 2), name=f"{block_name}_pool")(x)
    if spatial_dropout > 0.0:
        x = SpatialDropout3D(spatial_dropout, name=f"{block_name}_sdrop")(x)
    return x


def build_3d_cnn(
    input_shape: tuple[int, int, int, int] = (*DEFAULT_VOLUME_SHAPE, 1),
    num_classes: int = NUM_CLASSES,
    base_filters: int = 32,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> Model:
    """
    Build and compile a 4-stage 3D CNN for volumetric brain MRI classification.

    Input shape : (Depth, Height, Width, 1)
    Output shape: (4,) softmax probabilities over Alzheimer's CDR stages.
    """
    if len(input_shape) != 4:
        raise ValueError(f"Expected 4D input_shape (D, H, W, C), got {input_shape}")

    inputs = Input(shape=input_shape, name="mri_3d_volume")

    x = conv3d_block(
        inputs,
        filters=base_filters,
        weight_decay=weight_decay,
        spatial_dropout=0.10,
        double_conv=True,
        block_name="stage1",
    )
    x = conv3d_block(
        x,
        filters=base_filters * 2,
        weight_decay=weight_decay,
        spatial_dropout=0.15,
        double_conv=True,
        block_name="stage2",
    )
    x = conv3d_block(
        x,
        filters=base_filters * 4,
        weight_decay=weight_decay,
        spatial_dropout=0.20,
        double_conv=False,
        block_name="stage3",
    )
    x = conv3d_block(
        x,
        filters=base_filters * 8,
        weight_decay=weight_decay,
        spatial_dropout=0.0,
        double_conv=False,
        block_name="stage4",
    )

    x = GlobalAveragePooling3D(name="global_avg_pool_3d")(x)
    reg = regularizers.l2(weight_decay) if weight_decay > 0 else None
    x = Dense(128, activation="relu", kernel_regularizer=reg, name="fc1")(x)
    x = Dropout(dropout_rate, name="fc1_dropout")(x)
    outputs = Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="Alzheimers_3D_CNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
