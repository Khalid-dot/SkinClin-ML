import os
import json

from torchvision import datasets, transforms
from torchvision.datasets.folder import ImageFolder, default_loader
import torch

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data import create_transform

from torch.utils.data import Dataset   


class INatDataset(ImageFolder):
    def __init__(self, root, train=True, year=2018, transform=None, target_transform=None,
                 category='name', loader=default_loader):
        self.transform = transform
        self.loader = loader
        self.target_transform = target_transform
        self.year = year
        path_json = os.path.join(
            root, f'{"train" if train else "val"}{year}.json')
        with open(path_json) as json_file:
            data = json.load(json_file)

        with open(os.path.join(root, 'categories.json')) as json_file:
            data_catg = json.load(json_file)

        path_json_for_targeter = os.path.join(root, f"train{year}.json")

        with open(path_json_for_targeter) as json_file:
            data_for_targeter = json.load(json_file)

        targeter = {}
        indexer = 0
        for elem in data_for_targeter['annotations']:
            king = []
            king.append(data_catg[int(elem['category_id'])][category])
            if king[0] not in targeter.keys():
                targeter[king[0]] = indexer
                indexer += 1
        self.nb_classes = len(targeter)

        self.samples = []
        for elem in data['images']:
            cut = elem['file_name'].split('/')
            target_current = int(cut[2])
            path_current = os.path.join(root, cut[0], cut[2], cut[3])

            categors = data_catg[target_current]
            target_current_true = targeter[categors[category]]
            self.samples.append((path_current, target_current_true))
 

class JointDataset(Dataset):
    """
    Wraps DermNet and HAM10k datasets together.
    Each item returns (image, label, domain_flag)
    domain_flag: 0 = dermnet, 1 = ham
    """
    def __init__(self, dermnet_dataset, ham_dataset):
        self.dermnet = dermnet_dataset
        self.ham = ham_dataset
        self.dermnet_len = len(dermnet_dataset)
        self.ham_len = len(ham_dataset)
        # Total length = larger dataset * 2, cycling the smaller one
        self.total_len = self.dermnet_len + self.ham_len

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        if idx < self.dermnet_len:
            img, label = self.dermnet[idx]
            return img, label, 0  # domain 0 = dermnet
        else:
            ham_idx = (idx - self.dermnet_len) % self.ham_len
            img, label = self.ham[ham_idx]
            return img, label, 1  # domain 1 = ham


def build_dataset(is_train, args):
    transform = build_transform(is_train, args)

    if args.data_set == 'DERMNET':
        root = os.path.join(args.data_path, 'train' if is_train else 'test')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = len(dataset.classes)  # auto-detect (20 after cleanup)
        print(f"DermNet classes found: {nb_classes} -> {dataset.classes}")
        return dataset, nb_classes

    elif args.data_set == 'HAM10000':
        root = os.path.join(args.data_path, 'train' if is_train else 'test')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 7
        return dataset, nb_classes

    elif args.data_set == 'JOINT':
        # Build both datasets with same transform
        derm_root = os.path.join(args.dermnet_path, 'train' if is_train else 'test')
        ham_root  = os.path.join(args.ham_path,    'train' if is_train else 'test')
        derm_dataset = datasets.ImageFolder(derm_root, transform=transform)
        ham_dataset  = datasets.ImageFolder(ham_root,  transform=transform)
        
        args.num_classes_dermnet = len(derm_dataset.classes)
        args.num_classes_ham = 7
        
        joint = JointDataset(derm_dataset, ham_dataset)
        return joint, (args.num_classes_dermnet, args.num_classes_ham)

    elif args.data_set == 'PAD':
        root = os.path.join(args.data_path, 'train' if is_train else 'test')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = len(dataset.classes)
        return dataset, nb_classes

    else:
        raise ValueError(f"Unknown dataset: {args.data_set}")


def build_transform(is_train, args):
    resize_im = args.input_size > 32
    if is_train:
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
        )
        if not resize_im:
            # replace RandomResizedCropAndInterpolation with

            transform.transforms[0] = transforms.RandomCrop(
                args.input_size, padding=4)
        return transform

    t = []
    if resize_im:
        size = int((256 / 224) * args.input_size)
        t.append(
            # to maintain same ratio w.r.t. 224 images
            transforms.Resize(size, interpolation=3),
        )
        t.append(transforms.CenterCrop(args.input_size))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)
