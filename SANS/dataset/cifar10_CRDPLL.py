import torch
import torchvision.datasets as dsets
import torchvision.transforms as transforms
from torch.utils.data import Dataset

from dataset.autoaugment import CIFAR10Policy
from dataset.cutout import Cutout
# from .cutout import Cutout
from dataset.utils_algo import generate_uniform_cv_candidate_labels, generate_instancedependent_candidate_labels, \
    generate_uniform_noisy_candidate_labels
from dataset.wide_resnet import WideResNet


def load_cifar10(args):
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])

    original_train = dsets.CIFAR10(root=args.data_dir, train=True, download=True, transform=transforms.ToTensor())
    ori_data, ori_labels = original_train.data, torch.Tensor(original_train.targets).long()

    test_dataset = dsets.CIFAR10(root=args.data_dir, train=False, transform=test_transform)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=args.batch_size * 4, shuffle=False,
                                              num_workers=args.workers, \
                                              sampler=torch.utils.data.distributed.DistributedSampler(test_dataset,
                                                                                                      shuffle=False))

    if args.exp_type == 'rand':
        partialY_matrix = generate_uniform_cv_candidate_labels(args, ori_labels)
    elif args.exp_type == 'ins':
        ori_data = torch.Tensor(original_train.data)
        model = WideResNet(depth=28, num_classes=10, widen_factor=10, dropRate=0.3)
        model.load_state_dict(torch.load('./pmodel/cifar10.pt'))
        ori_data = ori_data.permute(0, 3, 1, 2)
        partialY_matrix = generate_instancedependent_candidate_labels(model, ori_data, ori_labels)
        ori_data = original_train.data

    temp = torch.zeros(partialY_matrix.shape)
    temp[torch.arange(partialY_matrix.shape[0]), ori_labels] = 1

    if torch.sum(partialY_matrix * temp) == partialY_matrix.shape[0]:
        print('Partial labels correctly loaded !')
    else:
        print('Inconsistent permutation !')

    print('Average candidate num: ', partialY_matrix.sum(1).mean())

    partial_training_dataset = CIFAR10_Partialize(ori_data, partialY_matrix.float(), ori_labels.float())

    train_sampler = torch.utils.data.distributed.DistributedSampler(partial_training_dataset)

    partial_training_dataloader = torch.utils.data.DataLoader(
        dataset=partial_training_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        num_workers=args.workers,
        pin_memory=True,
        sampler=train_sampler,
        drop_last=True
    )

    return partial_training_dataloader, partialY_matrix, train_sampler, test_loader


def load_noisy_cifar10(partial_rate, batch_size, noisy_rate=0, data_root='../data'):
    test_transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))])

    temp_train = dsets.CIFAR10(root=data_root, train=True, download=True, transform=transforms.ToTensor())
    data, labels = temp_train.data, torch.Tensor(temp_train.targets).long()
    # get original data and labels

    test_dataset = dsets.CIFAR10(root=data_root, train=False, transform=test_transform)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size * 10, shuffle=False,
                                              num_workers=10)
    # set test dataloader

    partialY = generate_uniform_noisy_candidate_labels(train_labels=labels, partial_rate=partial_rate, noisy_rate=noisy_rate)
    # generate partial labels
    temp = torch.zeros(partialY.shape)
    temp[torch.arange(partialY.shape[0]), labels] = 1
    if torch.sum(partialY * temp) == partialY.shape[0]:
        print('Running defualt PLL setting')
    else:
        print('Running noisy PLL setting')

    print('Average candidate num: ', partialY.sum(1).mean())

    partial_matrix_dataset = CIFAR10_Partialize(data, partialY.float(), labels.float())

    # train_sampler = torch.utils.data.distributed.DistributedSampler(partial_matrix_dataset)
    partial_matrix_gb_dataset = CIFAR10_GB_Dataset(data, partialY.float(), labels.float())
    gbs_dataloader = torch.utils.data.DataLoader(
        dataset=partial_matrix_gb_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=10,
        drop_last=False
    )


    partial_training_dataloader = torch.utils.data.DataLoader(
        dataset=partial_matrix_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=10,
        pin_memory=True,
        drop_last=True
    )

    return partial_training_dataloader, partialY, labels, test_loader


class CIFAR10_Partialize(Dataset):
    def __init__(self, images, given_partial_label_matrix, true_labels):
        self.ori_images = images
        self.given_partial_label_matrix = given_partial_label_matrix
        self.true_labels = true_labels

        self.transform1 = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, 4, padding_mode='reflect'),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])

        self.transform2 = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, 4, padding_mode='reflect'),
            CIFAR10Policy(),
            transforms.ToTensor(),
            Cutout(n_holes=1, length=16),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])

    def __len__(self):
        return len(self.true_labels)

    def __getitem__(self, index):
        ori_image = self.ori_images[index]
        each_image1 = self.transform1(self.ori_images[index])
        each_image2 = self.transform2(self.ori_images[index])
        each_image3 = self.transform2(self.ori_images[index])
        each_label = self.given_partial_label_matrix[index]
        each_true_label = self.true_labels[index]

        return each_image1, each_image2, each_image3, each_label, each_true_label, index


class CIFAR10_GB_Dataset(Dataset):
    def __init__(self, images, given_partial_label_matrix, true_labels):
        self.ori_images = images
        self.given_partial_label_matrix = given_partial_label_matrix
        self.true_labels = true_labels


    def __len__(self):
        return len(self.true_labels)

    def __getitem__(self, index):
        ori_image = self.ori_images[index]
        each_label = self.given_partial_label_matrix[index]
        each_true_label = self.true_labels[index]

        return ori_image, each_label, each_true_label, index
