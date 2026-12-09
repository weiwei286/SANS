import PIL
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
from .randaugment import RandomAugment


def load_noisy_fgvc100(partial_rate, batch_size, noisy_rate=0, data_root='../data'):
    test_transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])

    temp_train = dsets.FGVCAircraft(root=data_root, split='trainval', download=True, transform=transforms.ToTensor())
    # data, labels = temp_train.data, torch.Tensor(temp_train.targets)temp_train = dsets.FGVCAircraft(root=data_root, split='train', download=True, transform=transforms.ToTensor()).long()
    labels = torch.Tensor(temp_train._labels).long()
    # get original data and labels

    test_dataset = dsets.FGVCAircraft(root=data_root, split='test', transform=test_transform)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size * 4, shuffle=False,
                                              num_workers=8, pin_memory=False)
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

    partial_matrix_dataset = fgvc100_Partialize(temp_train._image_files, partialY.float(), labels.float())

    # train_sampler = torch.utils.data.distributed.DistributedSampler(partial_matrix_dataset)


    partial_training_dataloader = torch.utils.data.DataLoader(
        dataset=partial_matrix_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=10,
        pin_memory=True,
        drop_last=True
    )

    return partial_training_dataloader, partialY, labels, test_loader


class fgvc100_Partialize(Dataset):
    def __init__(self, image_files, given_partial_label_matrix, true_labels):
        self.image_files = image_files
        self.given_partial_label_matrix = given_partial_label_matrix
        self.true_labels = true_labels


        self.transform1 = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])

        self.transform2 = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            RandomAugment(3, 5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

    def __len__(self):
        return len(self.true_labels)

    def __getitem__(self, index):
        image_file = self.image_files[index]
        image = PIL.Image.open(image_file).convert("RGB")

        each_image_w = self.transform1(image)
        each_image_s = self.transform2(image)
        each_label = self.given_partial_label_matrix[index]
        each_true_label = self.true_labels[index]

        return each_image_w, each_image_s, each_label, each_true_label, index

