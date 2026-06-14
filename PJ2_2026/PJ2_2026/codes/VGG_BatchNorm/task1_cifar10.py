import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm


from data.loaders import get_cifar_loader
from models.my_network import MyCNN

# 固定随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def train_one_epoch(model,loader,criterion,optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader,desc="Training",leave=False):
        images, labels = images.to(device), labels.to(device)
        # 梯度清零 → 前向传播 → 反向传播 → 参数更新
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy

def train_one_epoch_l1(model,loader,criterion,optimizer,l1_lambda):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader,desc="Training",leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # L1正则化
        l1_loss = sum(param.abs().sum() for param in model.parameters())
        loss += l1_lambda * l1_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy

@torch.no_grad()
def evaluate(model,loader,criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader,desc="Evaluating",leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy

def train_model(model,train_loader,val_loader,criterion,optimizer,scheduler=None,epochs=50,save_path='best_model.pth'):
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0

    for epoch in range(1,epochs+1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{epochs}")
        # 训练
        train_loss, train_acc = train_one_epoch(model,train_loader,criterion,optimizer)
        # 验证
        val_loss, val_acc = evaluate(model,val_loader,criterion)
        # 学习率调整
        if scheduler is not None:
            scheduler.step()
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}%")
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved with val acc: {best_val_acc:.2f}%")
    return history
def train_model_l1(model, train_loader, val_loader, criterion, optimizer,scheduler, l1_lambda, epochs, save_path):
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0

    for epoch in range(1,epochs+1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{epochs}")

        train_loss, train_acc = train_one_epoch_l1(model,train_loader,criterion,optimizer,l1_lambda)
        val_loss, val_acc = evaluate(model,val_loader,criterion)

        if scheduler is not None:
            scheduler.step()
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved with val acc: {best_val_acc:.2f}%")
    print(f"Training completed. Best Val Acc: {best_val_acc:.2f}%")
    return history

def plot_curves(history,save_path='training_curves.png'):
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    # Loss曲线
        # Loss 曲线
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curve')
    ax1.legend()
    ax1.grid(True)

    # Accuracy 曲线
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    ax2.plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curve')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"训练曲线已保存到 {save_path}")

def visulize_filters(model,save_dir='filters'):
    # 可视化第一层卷积层的滤波器
    first_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            first_conv = m
            break

    if first_conv is None:
        print("No Conv2d layer found in the model.")
        return
    
    filters = first_conv.weight.detach().cpu()
    out_channels, in_channels= filters.shape[0], filters.shape[1]
    # 归一化到0-1范围
    f_min, f_max = filters.min(), filters.max()
    filters = (filters - f_min) / (f_max - f_min+1e-5)

    # 可视化滤波器
    cols = min(16, out_channels)  # 最多显示 16 个
    rows = in_channels  # RGB = 3 行
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))

    for col in range(cols):
        for row in range(rows):
            ax = axes[row, col] if rows > 1 else axes[col]
            ax.imshow(filters[col, row], cmap='gray')
            ax.axis('off')
            if row == 0:
                ax.set_title(f'F{col}', fontsize=8)

    plt.suptitle(f'First Conv Layer Filters ({out_channels} filters × {in_channels} channels)',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(save_dir, dpi=200)
    plt.close()
    print(f"滤波器可视化已保存到 {save_dir}")


@torch.no_grad()
def test_model(model,test_loader,criterion):
    test_loss, test_acc = evaluate(model,test_loader,criterion)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
    return test_loss, test_acc

def main():
    set_seed(42)
    # 超参数
    BATCH_SIZE = 128
    EPOCHS = 50
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    # 数据加载
    data_root = os.path.join(os.path.dirname(__file__),'VGG_BatchNorm','data')
    train_loader = get_cifar_loader(root=data_root, batch_size=BATCH_SIZE, shuffle=True,train=True)
    val_loader = get_cifar_loader(root=data_root, batch_size=BATCH_SIZE, shuffle=False,train=False)
    # 模型、损失函数、优化器
    model = MyCNN(num_classes=10, use_bn=True, use_dropout=True, dropout_rate=0.3, base_channels=64).to(device)
    print(f"Model has {model.count_parameters():,} trainable parameters.")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    # 训练模型
    save_dir = 'task1_results'
    os.makedirs(save_dir, exist_ok=True)

    history = train_model(model,train_loader,val_loader,criterion,optimizer,scheduler,epochs=EPOCHS,save_path=os.path.join(save_dir,'best_model.pth'))

    # 绘制训练曲线
    plot_curves(history,save_path=os.path.join(save_dir,'training_curves.png'))

    #测试
    model.load_state_dict(torch.load(os.path.join(save_dir,'best_model.pth')))
    test_loss, test_acc = test_model(model,val_loader,criterion)

    # 可视化滤波器
    visulize_filters(model,save_dir=os.path.join(save_dir,'filters.png'))

def expA_channels():
    # 对比不同的base_channels设置对模型性能的影响
    set_seed(42)
    # 超参数
    BATCH_SIZE = 128
    EPOCHS = 50
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    CHANNELS_LIST = [32, 64, 96, 128]

    # 数据加载
    data_root = os.path.join(os.path.dirname(__file__),'data')
    train_loader = get_cifar_loader(root=data_root, batch_size=BATCH_SIZE, shuffle=True,train=True)
    val_loader = get_cifar_loader(root=data_root, batch_size=BATCH_SIZE, shuffle=False,train=False)
    save_dir = 'task1_results/expA_channels'
    os.makedirs(save_dir, exist_ok=True)

    all_history = {}
    for base_channels in CHANNELS_LIST:
        print(f"\n{'='*50}")
        print(f"Training with base_channels={base_channels}")
        model = MyCNN(num_classes=10, use_bn=True, use_dropout=True, dropout_rate=0.3, base_channels=base_channels).to(device)
        print(f"Model has {model.count_parameters():,} trainable parameters.")
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        history = train_model(model,train_loader,val_loader,criterion,optimizer,scheduler,epochs=EPOCHS,save_path=os.path.join(save_dir,f'best_model_{base_channels}.pth'))
        all_history[base_channels] = history
        plot_curves(history,save_path=os.path.join(save_dir,f'training_curves_{base_channels}.png'))

    # 对比不同base_channels的训练曲线
    plot_comparison(all_history, save_dir, metric='val_acc', title='Validation Accuracy')
    plot_comparison(all_history, save_dir, metric='val_loss', title='Validation Loss')

    # 保存结果到 txt
    save_results_txt(
        [(f'channels={k}', v) for k, v in all_history.items()],
        save_dir, exp_name='Experiment A')
    print("\n实验 A 完成！请查看 task1_results/expA_channels/ 目录。")
def expB_regularization():
    # 对比不同正则化方法（L2权重衰减、L1正则化）对模型性能的影响
    set_seed(42)
    # 超参数
    BATCH_SIZE = 128
    EPOCHS = 50
    LEARNING_RATE = 0.001
    BASE_CHANNELS = 64

    # 数据加载
    data_root = os.path.join(os.path.dirname(__file__),'data')
    train_loader = get_cifar_loader(root=data_root, batch_size=BATCH_SIZE, shuffle=True,train=True)
    val_loader = get_cifar_loader(root=data_root, batch_size=BATCH_SIZE, shuffle=False,train=False)
    save_dir = 'task1_results/expB_regularization'
    os.makedirs(save_dir, exist_ok=True)

    results = []

    # 实验B1：无正则化
    print(f"\n{'='*50}")
    print("Experiment B1: No Regularization")
    print(f"\n{'='*50}")

    model = MyCNN(num_classes=10, use_bn=True, use_dropout=True, dropout_rate=0.3, base_channels=BASE_CHANNELS).to(device)
    print(f"Model has {model.count_parameters():,} trainable parameters.")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)  # No weight decay
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history_no_reg = train_model(model,train_loader,val_loader,criterion,optimizer,scheduler,epochs=EPOCHS,save_path=os.path.join(save_dir,'best_model_no_reg.pth'))
    results.append(('No Regularization', history_no_reg))
    plot_curves(history_no_reg,save_path=os.path.join(save_dir,'training_curves_no_reg.png'))

    # 实验B2：L2权重衰减
    print(f"\n{'='*50}")
    print("Experiment B2: L2 Weight Decay")
    print(f"\n{'='*50}")

    model = MyCNN(num_classes=10, use_bn=True, use_dropout=True, dropout_rate=0.3, base_channels=BASE_CHANNELS).to(device)
    print(f"Model has {model.count_parameters():,} trainable parameters.")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)  # L2 weight decay
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history_l2 = train_model(model,train_loader,val_loader,criterion,optimizer,scheduler,epochs=EPOCHS,save_path=os.path.join(save_dir,'best_model_l2.pth'))
    results.append(('L2 Weight Decay', history_l2))
    plot_curves(history_l2,save_path=os.path.join(save_dir,'training_curves_l2.png'))

    # 实验B3：L1正则化
    print(f"\n{'='*50}")
    print("Experiment B3: L1 Regularization (lambda=1e-5)")
    print(f"\n{'='*50}")

    model = MyCNN(num_classes=10, use_bn=True, use_dropout=True, dropout_rate=0.3, base_channels=BASE_CHANNELS).to(device)
    print(f"Model has {model.count_parameters():,} trainable parameters.")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)  # L1 only
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history_l1 = train_model_l1(model, train_loader, val_loader, criterion, optimizer,
                                scheduler, l1_lambda=1e-5, epochs=EPOCHS,
                                save_path=os.path.join(save_dir, 'best_model_l1.pth'))
    results.append(('L1 Regularization (λ=1e-5)', history_l1))
    plot_curves(history_l1, save_path=os.path.join(save_dir, 'training_curves_l1.png'))

    # 实验B4:CrossEntropyLoss + LabelSmoothing
    print(f"\n{'='*50}")
    print("Experiment B4: CrossEntropyLoss + LabelSmoothing")
    print(f"\n{'='*50}")

    model = MyCNN(num_classes=10, use_bn=True, use_dropout=True, dropout_rate=0.3, base_channels=BASE_CHANNELS).to(device)
    print(f"Model has {model.count_parameters():,} trainable parameters.")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label Smoothing
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)  # L2 weight decay
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    hist = train_model(model,train_loader,val_loader,criterion,optimizer,scheduler,epochs=EPOCHS,save_path=os.path.join(save_dir,'best_smo.pth'))
    results.append(('CrossEntropyLoss + LabelSmoothing', hist))
    plot_curves(hist,save_path=os.path.join(save_dir,'training_curves_label_smoothing.png'))
    # ========== 汇总对比 ==========
    plot_experiment_comparison(results, save_dir, exp_name='Experiment B')
    save_results_txt(results, save_dir, exp_name='Experiment B')
    print("\n实验 B 完成！请查看 task1_results/expB_regularization/ 目录。")

def save_results_txt(results, save_dir, exp_name='Experiment'):
    """把每组实验的最佳准确率写入 results.txt"""
    with open(os.path.join(save_dir, 'results.txt'), 'w', encoding='utf-8') as f:
        f.write(f"{'='*50}\n")
        f.write(f"  {exp_name} Results Summary\n")
        f.write(f"{'='*50}\n\n")
        f.write(f"{'Configuration':<40} {'Best Val Acc':>15}\n")
        f.write(f"{'-'*55}\n")

        best_overall = 0.0
        best_config = ''
        for label, hist in results:
            best_acc = max(hist['val_acc'])
            f.write(f"{label:<40} {best_acc:>13.2f}%\n")
            if best_acc > best_overall:
                best_overall = best_acc
                best_config = label

        f.write(f"{'-'*55}\n")
        f.write(f"🏆 最佳: {best_config} → {best_overall:.2f}%\n")
    print(f"结果汇总已保存到 {os.path.join(save_dir, 'results.txt')}")


def plot_comparison(all_histories, save_dir, metric='val_acc', title='Comparison'):
    """把多组实验的曲线画在同一张图上对比"""
    plt.figure(figsize=(10, 6))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', '^', 'D']

    for idx, (base_c, hist) in enumerate(all_histories.items()):
        epochs = range(1, len(hist[metric]) + 1)
        n_params = sum(p.numel() for p in
                       MyCNN(base_channels=base_c).parameters()
                       if p.requires_grad)
        label = f'c={base_c} ({n_params:,} params)'

        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]

        # 每 5 个 epoch 画一个标记点
        markevery = max(1, len(epochs) // 6)
        plt.plot(epochs, hist[metric], color=color, marker=marker,
                 markevery=markevery, linewidth=1.5, markersize=6, label=label)

    plt.xlabel('Epoch', fontsize=12)
    ylabel = 'Accuracy' if 'acc' in metric else 'Loss'
    plt.ylabel(ylabel, fontsize=12)
    plt.title(f'Experiment A: {title} vs Base Channels', fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    filename = 'comparison_acc.png' if 'acc' in metric else 'comparison_loss.png'
    plt.savefig(os.path.join(save_dir, filename), dpi=200)
    plt.close()
    print(f"对比图已保存到 {os.path.join(save_dir, filename)}")

def plot_experiment_comparison(results, save_dir, exp_name='Experiment'):
    """把多组实验结果画在同一张图上对比"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    for idx, (label, hist) in enumerate(results):
        epochs = range(1, len(hist['val_acc']) + 1)
        color = colors[idx % len(colors)]

        # 验证准确率
        ax1.plot(epochs, hist['val_acc'], color=color, linewidth=1.5,
                 label=f'{label} (best={max(hist["val_acc"]):.1f}%)')
        # 验证 Loss
        ax2.plot(epochs, hist['val_loss'], color=color, linewidth=1.5, label=label)

    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Val Accuracy (%)')
    ax1.set_title(f'{exp_name}: Validation Accuracy')
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Val Loss')
    ax2.set_title(f'{exp_name}: Validation Loss')
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comparison.png'), dpi=200)
    plt.close()
    print(f"对比图已保存")


def expC_activations():
    """实验C：对比不同激活函数的性能 —— ReLU / LeakyReLU / GELU / SiLU"""
    set_seed(42)

    # ========== 实验参数 ==========
    BATCH_SIZE = 128
    EPOCHS = 50
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    BASE_CHANNELS = 64

    # 4 种激活函数
    ACTIVATIONS = ['relu', 'leakyrelu', 'gelu', 'silu']
    DISPLAY_NAMES = {
        'relu': 'ReLU',
        'leakyrelu': 'LeakyReLU',
        'gelu': 'GELU',
        'silu': 'SiLU (Swish)',
    }

    # 数据
    data_root = os.path.join(os.path.dirname(__file__), 'data')
    train_loader = get_cifar_loader(root=data_root, train=True,
                                     batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = get_cifar_loader(root=data_root, train=False,
                                     batch_size=BATCH_SIZE, shuffle=False)

    save_dir = 'task1_results/expC_activations'
    os.makedirs(save_dir, exist_ok=True)

    results = []

    for act_name in ACTIVATIONS:
        display_name = DISPLAY_NAMES[act_name]
        print(f"\n{'#'  *60}")
        print(f"#  实验 C: 激活函数 = {display_name}")
        print(f"{'#'*60}")

        model = MyCNN(num_classes=10, use_bn=True, use_dropout=True,
                      dropout_rate=0.3, base_channels=BASE_CHANNELS,
                      activation=act_name).to(device)
        print(f"可训练参数量: {model.count_parameters():,}")

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE,
                               weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        history = train_model(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            epochs=EPOCHS,
            save_path=os.path.join(save_dir, f'best_model_{act_name}.pth'))
        results.append((display_name, history))
        plot_curves(history,
                    save_path=os.path.join(save_dir, f'curves_{act_name}.png'))

    # 汇总对比
    plot_experiment_comparison(results, save_dir, exp_name='Experiment C')
    save_results_txt(results, save_dir, exp_name='Experiment C')
    print("\n实验 C 完成！请查看 task1_results/expC_activations/ 目录。")


def expD_optimizers():
    """实验D：对比不同优化器的性能 —— Adam / SGD+Momentum / RMSprop / AdamW"""
    set_seed(42)

    # ========== 实验参数 ==========
    BATCH_SIZE = 128
    EPOCHS = 50
    BASE_CHANNELS = 64

    # 每种优化器的配置：(显示名, 优化器类, 学习率, weight_decay, momentum_kwargs)
    OPT_CONFIGS = [
        ('Adam',          optim.Adam,          0.001, 1e-4, {}),
        ('SGD+Momentum',  optim.SGD,           0.01,  5e-4, {'momentum': 0.9, 'nesterov': True}),
        ('RMSprop',       optim.RMSprop,       0.001, 1e-4, {'momentum': 0.9}),
        ('AdamW',         optim.AdamW,         0.001, 1e-4, {}),
    ]

    # 数据
    data_root = os.path.join(os.path.dirname(__file__), 'data')
    train_loader = get_cifar_loader(root=data_root, train=True,
                                     batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = get_cifar_loader(root=data_root, train=False,
                                     batch_size=BATCH_SIZE, shuffle=False)

    save_dir = 'task1_results/expD_optimizers'
    os.makedirs(save_dir, exist_ok=True)

    results = []

    for opt_name, opt_class, lr, wd, kwargs in OPT_CONFIGS:
        print(f"\n{'#'*60}")
        print(f"#  实验 D: 优化器 = {opt_name} (lr={lr}, wd={wd})")
        print(f"{'#'*60}")

        model = MyCNN(num_classes=10, use_bn=True, use_dropout=True,
                      dropout_rate=0.3, base_channels=BASE_CHANNELS,
                      activation='relu').to(device)
        print(f"可训练参数量: {model.count_parameters():,}")

        criterion = nn.CrossEntropyLoss()
        optimizer = opt_class(model.parameters(), lr=lr, weight_decay=wd, **kwargs)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        history = train_model(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            epochs=EPOCHS,
            save_path=os.path.join(save_dir, f'best_model_{opt_name}.pth'))
        results.append((opt_name, history))
        plot_curves(history,
                    save_path=os.path.join(save_dir, f'curves_{opt_name}.png'))

    # 汇总对比
    plot_experiment_comparison(results, save_dir, exp_name='Experiment D')
    save_results_txt(results, save_dir, exp_name='Experiment D')
    print("\n实验 D 完成！请查看 task1_results/expD_optimizers/ 目录。")


if __name__ == "__main__":
    # main()
    expA_channels()
    expB_regularization()
    expC_activations()
    expD_optimizers()