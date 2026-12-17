# Referências

Artigos e materiais citados nos notebooks das aulas 04, 06 e 09, organizados pelo notebook em que aparecem. Quando um trabalho aparece em mais de um notebook, ele é listado só na primeira vez.

## Aula 04: Segmentação (`segmentacao.ipynb`)

- Ronneberger, O., Fischer, P. e Brox, T. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI, 2015.
- He, K., Gkioxari, G., Dollár, P. e Girshick, R. *Mask R-CNN*. ICCV, 2017.
- Kirillov, A., He, K., Girshick, R., Rother, C. e Dollár, P. *Panoptic Segmentation*. CVPR, 2019.
- Cheng, B., Misra, I., Schwing, A. G., Kirillov, A. e Girdhar, R. *Masked-attention Mask Transformer for Universal Image Segmentation* (Mask2Former). CVPR, 2022.
- Neubeck, A. e Van Gool, L. *Efficient Non-Maximum Suppression*. ICPR, 2006.
- Bodla, N., Singh, B., Chellappa, R. e Davis, L. S. *Soft-NMS: Improving Object Detection With One Line of Code*. ICCV, 2017.
- Shi, W. et al. *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network* (pixel shuffle). CVPR, 2016.
- Odena, A., Dumoulin, V. e Olah, C. *Deconvolution and Checkerboard Artifacts*. Distill, 2016.
- Milletari, F., Navab, N. e Ahmadi, S.-A. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation* (Dice loss). 3DV, 2016.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K. e Dollár, P. *Focal Loss for Dense Object Detection*. ICCV, 2017.
- Kervadec, H. et al. *Boundary Loss for Highly Unbalanced Segmentation*. MIDL, 2019.
- Chen, L.-C., Papandreou, G., Kokkinos, I., Murphy, K. e Yuille, A. L. *DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs*. IEEE TPAMI, 2018.
- Xie, E. et al. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*. NeurIPS, 2021.
- Kirillov, A. et al. *Segment Anything*. ICCV, 2023.
- Howard, A. et al. *Searching for MobileNetV3* (modelo LR-ASPP usado na seção do modelo pré-treinado). ICCV, 2019.
- Lin, T.-Y. et al. *Microsoft COCO: Common Objects in Context*. ECCV, 2014.
- Everingham, M., Van Gool, L., Williams, C. K. I., Winn, J. e Zisserman, A. *The PASCAL Visual Object Classes (VOC) Challenge*. International Journal of Computer Vision, 2010.

## Aula 04: Transformers (`transformers.ipynb`)

- Vaswani, A. et al. *Attention Is All You Need*. NeurIPS, 2017.
- Hochreiter, S. e Schmidhuber, J. *Long Short-Term Memory*. Neural Computation, 1997.
- Devlin, J., Chang, M.-W., Lee, K. e Toutanova, K. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL, 2019.
- Radford, A. et al. *Language Models are Unsupervised Multitask Learners* (GPT-2). Relatório técnico da OpenAI, 2019.
- Brown, T. et al. *Language Models are Few-Shot Learners* (GPT-3). NeurIPS, 2020.
- Su, J. et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding* (RoPE). Neurocomputing, 2024.
- He, K., Zhang, X., Ren, S. e Sun, J. *Deep Residual Learning for Image Recognition* (conexões residuais, ResNet). CVPR, 2016.
- Ba, J. L., Kiros, J. R. e Hinton, G. E. *Layer Normalization*. arXiv, 2016.
- Alammar, J. *The Illustrated Transformer*. Blog, 2018.

## Aula 04: Vision Transformer (`vit.ipynb`)

- Dosovitskiy, A. et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR, 2021.
- LeCun, Y., Bottou, L., Bengio, Y. e Haffner, P. *Gradient-Based Learning Applied to Document Recognition* (MNIST). Proceedings of the IEEE, 1998.
- Deng, J. et al. *ImageNet: A Large-Scale Hierarchical Image Database*. CVPR, 2009.
- Sun, C., Shrivastava, A., Singh, S. e Gupta, A. *Revisiting Unreasonable Effectiveness of Data in Deep Learning Era* (JFT). ICCV, 2017.

## Aula 04: ViTs modernos (`vit_moderno.ipynb`)

- Touvron, H. et al. *Training Data-Efficient Image Transformers & Distillation Through Attention* (DeiT). ICML, 2021.
- Liu, Z. et al. *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV, 2021.
- He, K., Chen, X., Xie, S., Li, Y., Dollár, P. e Girshick, R. *Masked Autoencoders Are Scalable Vision Learners* (MAE). CVPR, 2022.
- Caron, M. et al. *Emerging Properties in Self-Supervised Vision Transformers* (DINO). ICCV, 2021.
- Oquab, M. et al. *DINOv2: Learning Robust Visual Features without Supervision*. Transactions on Machine Learning Research, 2024.
- Assran, M. et al. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA). CVPR, 2023.

## Aula 06: Convoluções leves (`convolucoes_leves.ipynb`)

- Lin, M., Chen, Q. e Yan, S. *Network In Network* (convolução 1×1 e *global average pooling*). ICLR, 2014.
- Xie, S., Girshick, R., Dollár, P., Tu, Z. e He, K. *Aggregated Residual Transformations for Deep Neural Networks* (ResNeXt). CVPR, 2017.
- Zhang, X., Zhou, X., Lin, M. e Sun, J. *ShuffleNet: An Extremely Efficient Convolutional Neural Network for Mobile Devices*. CVPR, 2018.
- Chollet, F. *Xception: Deep Learning with Depthwise Separable Convolutions*. CVPR, 2017.
- Tan, M. e Le, Q. V. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML, 2019.
- Hu, J., Shen, L. e Sun, G. *Squeeze-and-Excitation Networks*. CVPR, 2018.
- Ioffe, S. e Szegedy, C. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML, 2015.
- Alpaydin, E. e Kaynak, C. *Optical Recognition of Handwritten Digits* (base do `load_digits`). UCI Machine Learning Repository, 1998.

## Aula 06: MobileNet (`mobilenet.ipynb`)

- Howard, A. G. et al. *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications*. arXiv, 2017.
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. e Chen, L.-C. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR, 2018.
- Howard, A. et al. *Searching for MobileNetV3*. ICCV, 2019.
- Tan, M. et al. *MnasNet: Platform-Aware Neural Architecture Search for Mobile*. CVPR, 2019.
- Yang, T.-J. et al. *NetAdapt: Platform-Aware Neural Network Adaptation for Mobile Applications*. ECCV, 2018.
- Ramachandran, P., Zoph, B. e Le, Q. V. *Searching for Activation Functions* (swish). arXiv, 2017.
- Simonyan, K. e Zisserman, A. *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG). ICLR, 2015.
- Selvaraju, R. R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV, 2017.

## Aula 09: Aceleração em hardware (`aceleracao.ipynb`)

- Micikevicius, P. et al. *Mixed Precision Training*. ICLR, 2018.
- Jouppi, N. P. et al. *In-Datacenter Performance Analysis of a Tensor Processing Unit*. ISCA, 2017.

## Aula 09: Portabilidade mobile (`portabilidade.ipynb`)

- Bai, J., Lu, F., Zhang, K. et al. *ONNX: Open Neural Network Exchange*. GitHub, 2019.
- Jacob, B. et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR, 2018.

## Aplicações: classificação de lesões de pele

Dois trabalhos que usam ideias destas aulas em dermatologia. O DerMAE usa pré-treino com MAE em ViTs, destilação para modelos menores (ViT-B e EfficientNet-B0) e geração de imagens sintéticas por difusão. O DermAI usa redes leves (MobileNet, EfficientNet e outras) rodando no próprio celular.

- Filho, F., Cunha, K., Papais, F., dos Santos, E., Mota, R., Bezerra, T., Medeiros, E., Borba, P. e Ren, T. I. *DERMAE: Improving Skin Lesion Classification Through Conditioned Latent Diffusion and MAE Distillation*. 2026 IEEE 23rd International Symposium on Biomedical Imaging (ISBI), Londres, 2026, p. 1-4. DOI: 10.1109/ISBI61048.2026.11515461.
- Bezerra, T., dos Santos, E., Cunha, K., Mota, R., Papais, F., Filho, F., Lopes, N., Medeiros, É., Araujo, J., Cruz, S., Borba, P. e Ren, T. I. *DermAI: Clinical Dermatology Acquisition Through Quality-Driven Image Collection for AI Classification in Mobile*. 2026 IEEE 23rd International Symposium on Biomedical Imaging (ISBI), Londres, 2026, p. 1-4. DOI: 10.1109/ISBI61048.2026.11515400.
