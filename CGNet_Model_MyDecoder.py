
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import matplotlib.pyplot as plt
from CGNet.ChangeGuideModule import *
from ChangeFormerV4_MyEncoder import *

################################################################################################
######################### Encorder of ChangeFormer1 + CGNet Decoder ############################
################################################################################################

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio = 8, device=None):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channels,in_channels//ratio,1,bias=False, device=device)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_channels//ratio, in_channels,1,bias=False, device=device)
        self.sigmod = nn.Sigmoid()
    def forward(self,x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmod(out)

class SpatialAttention(nn.Module):
    def __init__(self, device=None):
        super(SpatialAttention,self).__init__()
        self.conv1 = nn.Conv2d(2,1,7,padding=3,bias=False, device=device)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x,dim=1,keepdim=True)
        max_out = torch.max(x,dim=1,keepdim=True,out=None)[0]

        x = torch.cat([avg_out,max_out],dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)



######################## CGNet Model ########################

class CGNet(nn.Module):
    def __init__(self, device=None):
        super(CGNet, self).__init__()
        # vgg16_bn = models.vgg16_bn(pretrained=True)
        # self.inc = vgg16_bn.features[:5]  # 64
        # self.down1 = vgg16_bn.features[5:12]  # 128
        # self.down2 = vgg16_bn.features[12:22]  # 256
        # self.down3 = vgg16_bn.features[22:32]  # 512
        # self.down4 = vgg16_bn.features[32:42]  # 512

        self.Tenc = EncoderTransformer_x3(device=device)

        self.conv_reduce_1 = BasicConv2d(32*2,32,3,1,1, device=device) 
        self.conv_reduce_2 = BasicConv2d(64*2,64,3,1,1, device=device)
        self.conv_reduce_3 = BasicConv2d(128*2,128,3,1,1, device=device)
        self.conv_reduce_4 = BasicConv2d(256*2,256,3,1,1, device=device)
        self.conv_reduce_5 = BasicConv2d(512*2,512,3,1,1, device=device)


        self.up_layer4 = BasicConv2d(512,512,3,1,1, device=device)
        self.up_layer3 = BasicConv2d(512,512,3,1,1, device=device)
        self.up_layer2 = BasicConv2d(256,256,3,1,1, device=device)

        self.decoder1 = nn.Sequential(BasicConv2d(512,64,3,1,1, device=device),nn.Conv2d(64,1,3,1,1, device=device))
        self.decoder2 = nn.Sequential(BasicConv2d(256,32,3,1,1, device=device),nn.Conv2d(32,1,3,1,1, device=device))  # hazem added
        self.decoder3 = nn.Sequential(BasicConv2d(128,16,3,1,1, device=device),nn.Conv2d(16,1,3,1,1, device=device))  # hazem added
        self.decoder4 = nn.Sequential(BasicConv2d(64,8,3,1,1, device=device),nn.Conv2d(8,1,3,1,1, device=device))

        self.decoder_final = nn.Sequential(BasicConv2d(64,16,3,1,1, device=device),nn.Conv2d(16,1,1, device=device))

        self.cgm_2 = ChangeGuideModule(128, device=device)
        self.cgm_3 = ChangeGuideModule(256, device=device)
        self.cgm_4 = ChangeGuideModule(512, device=device)
        self.cgm_5 = ChangeGuideModule(512, device=device)

        #相比v2 额外的模块   Additional modules compared to v2
        self.upsample2x=nn.UpsamplingBilinear2d(scale_factor=2)
        self.decoder_module5 = BasicConv2d(768,512,3,1,1, device=device)
        self.decoder_module4 = BasicConv2d(640,256,3,1,1, device=device)
        self.decoder_module3 = BasicConv2d(320,128,3,1,1, device=device)
        self.decoder_module2 = BasicConv2d(160,64,3,1,1, device=device)

        self.sigmoid = nn.Sigmoid()

        self.ca1 = ChannelAttention(32, device=device)
        self.sa1 = SpatialAttention(device=device)
        self.ca2 = ChannelAttention(64, device=device)
        self.sa2 = SpatialAttention(device=device)
        self.ca3 = ChannelAttention(128, device=device)
        self.sa3 = SpatialAttention(device=device)
        self.ca4 = ChannelAttention(256, device=device)
        self.sa4 = SpatialAttention(device=device)
        self.ca5 = ChannelAttention(512, device=device)
        self.sa5 = SpatialAttention(device=device)

    # def forward(self, A,B=None):
    #     if B == None:
    #         B = A

    def forward(self,A,B):

        size = A.size()[2:]

        [fx1, fx2] = [self.Tenc(A), self.Tenc(B)]

        # print (len(fx1))  # 4

        layer1_A = fx1[0]  #; print ("layer1_A:  ", layer1_A.shape)  # [1, 32, 128, 128]
        layer2_A = fx1[1]  #; print ("layer2_A:  ", layer2_A.shape)  # [1, 64, 64, 64]
        layer3_A = fx1[2]  #; print ("layer3_A:  ", layer3_A.shape)  # [1, 128, 32, 32]
        layer4_A = fx1[3]  #; print ("layer4_A:  ", layer4_A.shape)  # [1, 256, 16, 16]
        layer5_A = fx1[4]  #; print ("layer5_A:  ", layer5_A.shape)  # [1, 512, 8, 8]

        layer1_B = fx2[0]
        layer2_B = fx2[1]
        layer3_B = fx2[2]
        layer4_B = fx2[3]
        layer5_B = fx2[4]

        # layer1_A = self.ca1(layer1_A) * layer1_A
        # layer1_A = self.sa1(layer1_A) * layer1_A
        # layer2_A = self.ca2(layer2_A) * layer2_A
        # layer2_A = self.sa2(layer2_A) * layer2_A
        # layer3_A = self.ca3(layer3_A) * layer3_A
        # layer3_A = self.sa3(layer3_A) * layer3_A
        # layer4_A = self.ca4(layer4_A) * layer4_A
        # layer4_A = self.sa4(layer4_A) * layer4_A
        # layer5_A = self.ca5(layer5_A) * layer5_A
        # layer5_A = self.sa5(layer5_A) * layer5_A


        # layer1_B = self.ca1(layer1_B) * layer1_B
        # layer1_B = self.sa1(layer1_B) * layer1_B
        # layer2_B = self.ca2(layer2_B) * layer2_B
        # layer2_B = self.sa2(layer2_B) * layer2_B
        # layer3_B = self.ca3(layer3_B) * layer3_B
        # layer3_B = self.sa3(layer3_B) * layer3_B
        # layer4_B = self.ca4(layer4_B) * layer4_B
        # layer4_B = self.sa4(layer4_B) * layer4_B
        # layer5_B = self.ca5(layer5_B) * layer5_B
        # layer5_B = self.sa5(layer5_B) * layer5_B



        layer1 = torch.cat((layer1_B,layer1_A),dim=1)  #; print ("layer1:  ", layer1.shape)  # [1, 64, 128, 128]
        layer2 = torch.cat((layer2_B,layer2_A),dim=1)  #; print ("layer2:  ", layer2.shape)  # [1, 128, 64, 64]
        layer3 = torch.cat((layer3_B,layer3_A),dim=1)  #; print ("layer3:  ", layer3.shape)  # [1, 256, 32, 32]]
        layer4 = torch.cat((layer4_B,layer4_A),dim=1)  #; print ("layer4:  ", layer4.shape)  # [1, 512, 16, 16]
        layer5 = torch.cat((layer5_B,layer5_A),dim=1)  #; print ("layer5:  ", layer5.shape)  # [1, 1024, 8, 8]

        # layer1 = self.ca1(layer1) * layer1   #; print ("layer1 after ca1:  ", layer1.shape)  # [1, 128, 64, 64]
        # layer1 = self.sa1(layer1) * layer1
        # layer2 = self.ca2(layer2) * layer2
        # layer2 = self.sa2(layer2) * layer2
        # layer3 = self.ca3(layer3) * layer3
        # layer3 = self.sa3(layer3) * layer3
        # layer4 = self.ca4(layer4) * layer4
        # layer4 = self.sa4(layer4) * layer4


        layer1 = self.conv_reduce_1(layer1)   #; print ("layer1 after conv_reduce_1:  ", layer1.shape)  # [1, 32, 128, 128]
        layer2 = self.conv_reduce_2(layer2)   #; print ("layer2 after conv_reduce_2:  ", layer2.shape)  # [1, 64, 64, 64]
        layer3 = self.conv_reduce_3(layer3)   #; print ("layer3 after conv_reduce_3:  ", layer3.shape)  # [1, 128, 32, 32]
        layer4 = self.conv_reduce_4(layer4)   #; print ("layer4 after conv_reduce_4:  ", layer4.shape)  # [1, 256, 16, 16]
        layer5 = self.conv_reduce_5(layer5)   #; print ("layer5 after conv_reduce_4:  ", layer5.shape)  # [1, 512, 8, 8]


        layer1 = self.ca1(layer1) * layer1   #; print ("layer1 after ca1:  ", layer1.shape)  # [1, 128, 64, 64]
        layer1 = self.sa1(layer1) * layer1
        layer2 = self.ca2(layer2) * layer2
        layer2 = self.sa2(layer2) * layer2
        layer3 = self.ca3(layer3) * layer3
        layer3 = self.sa3(layer3) * layer3
        layer4 = self.ca4(layer4) * layer4
        layer4 = self.sa4(layer4) * layer4


        # print ("layer1:   ", layer1.shape)  # 1, 128, 128, 128
        # print ("layer2:   ", layer2.shape)  # 1, 256, 64, 64
        # print ("layer3:   ", layer3.shape)  #[1, 512, 32, 32]       
        # print ("layer4:   ", layer4.shape)  #[1, 512, 16, 16]

        # layer4 = self.up_layer4(layer4)
        #
        # layer3 = self.up_layer3(layer3)
        #
        # layer2 = self.up_layer2(layer2)

        layer5_1 = F.interpolate(layer5, layer4.size()[2:], mode='bilinear', align_corners=True) #; print ("layer5_1:  ", layer5_1.shape)  #[1, 512, 16, 16]
        layer4_1 = F.interpolate(layer4, layer3.size()[2:], mode='bilinear', align_corners=True) #; print ("layer4_1:  ", layer4_1.shape)  #[1, 256, 32, 32]
        layer3_1 = F.interpolate(layer3, layer2.size()[2:], mode='bilinear', align_corners=True) #; print ("layer3_1:  ", layer3_1.shape)  #[1, 128, 64, 64]
        layer2_1 = F.interpolate(layer2, layer1.size()[2:], mode='bilinear', align_corners=True) #; print ("layer2_1:  ", layer2_1.shape)  #[1, 64, 128, 128]
        # feature_fuse = torch.cat((layer1,layer2_1,layer3_1,layer4_1),dim=1)

        feature_fuse1=layer5_1              #; print ("feature_fuse1:  ", feature_fuse1.shape)  #[1, 512, 16, 16]
        feature_fuse2=layer4_1              #; print ("feature_fuse1:  ", feature_fuse1.shape)  #[1, 256, 128, 128]
        feature_fuse3=layer3_1              #; print ("feature_fuse2:  ", feature_fuse2.shape)  #[1, 256, 128, 128]
        feature_fuse4=layer2_1              #; print ("feature_fuse3:  ", feature_fuse3.shape)  #[1, 256, 128, 128]

        change_map1 = self.decoder1(feature_fuse1)             #; print ("change map1 shape after decoder: ", change_map1.shape)  #[1, 1, 16, 16]
        change_map2 = self.decoder2(feature_fuse2)             #; print ("change map2 shape after decoder: ", change_map2.shape)  #[1, 1, 32, 32]
        change_map3 = self.decoder3(feature_fuse3)             #; print ("change map3 shape after decoder: ", change_map3.shape)  #[1, 1, 64, 64]
        change_map4 = self.decoder4(feature_fuse4)             #; print ("change map4 shape after decoder: ", change_map4.shape)  #[1, 1, 128, 128]
           

        layer5 = self.cgm_5(layer5, change_map1)     #; print ("layer5 after cgm5:  ", layer5.shape)   #[1, 512, 8, 8]
        feature5 = self.decoder_module5(torch.cat([self.upsample2x(layer5),layer4],1))    # ; print ("feature5 after decoder module5:   ", feature5.shape)  # [1, 512, 16, 16]

        layer4 = self.cgm_4(feature5, change_map2)     #; print ("layer4 after cgm4:  ", layer4.shape)   #[1, 512, 16, 16]
        feature4=self.decoder_module4(torch.cat([self.upsample2x(layer4),layer3],1))     #; print ("feature4 after decoder module4:   ", feature4.shape)  # [1, 256, 32, 32]
        # print ("feature4:   ", feature4.shape)  # [1, 512, 32, 32]

        layer3 = self.cgm_3(feature4, change_map3)    #; print ("layer3 after cgm3:  ", layer3.shape)  #[[1, 256, 32, 32]]
        feature3 = self.decoder_module3(torch.cat([self.upsample2x(layer3),layer2],1))   #; print ("feature3 after decoder module3:   ", feature3.shape)  # [1, 128,64,64]

        layer2 = self.cgm_2(feature3, change_map4)    #; print ("layer2 after cgm2:  ", layer2.shape)  #[1, 128, 64, 64]
        layer1 = self.decoder_module2(torch.cat([self.upsample2x(layer2), layer1], 1))   #; print ("layer1 after decoder module2:   ", layer1.shape)  # [1, 64, 128, 128]
      
        #change_map = F.interpolate(change_map, size, mode='bilinear', align_corners=True)   #[1, 1, 256, 256]

        final_map = self.decoder_final(layer1)    #; print ("final_map:   ", final_map.shape)  #[1, 1, 128, 128]
        # print ("final_map:   ", final_map.shape)
        final_map = F.interpolate(final_map, size, mode='bilinear', align_corners=True)    #; print ("final_map after interpolate:   ", final_map.shape)  #[1, 1, 256, 256]
        # print (final_map.min(), final_map.max())  # tensor(-1.1961, grad_fn=<MinBackward1>) tensor(1.7514, grad_fn=<MaxBackward1>)

        final_map = self.sigmoid(final_map)
        # print (final_map.min(), final_map.max())
        return final_map #, change_map
    




if __name__ == "__main__":

        # model = models.vgg16_bn(pretrained=True)
        # import torchinfo
        # torchinfo.summary(model, input_size=[(1,3,256,256)])


        x1 = torch.rand([1, 3,256, 256])
        x2 = torch.rand([1, 3,256, 256])
        # # print ("x1 size: " , x1.size()[2:])
        # # print ("x1 min: ", x1.min(), "x1 max: ", x1.max())
        # # print ("x mean:", x1.mean(), "x std: ", x1.std())
        model = CGNet()
        y1 = model(x1, x2)
        print (y1.shape)   #[1, 8,256, 256]


        # import torchinfo
        # torchinfo.summary(model, input_size=[(1,3,256,256), (1,3,256,256)])


        # x1 = torch.rand([1, 16,256, 256])
        # # x2 = torch.rand([1, 3,256, 256])
        # # # print ("x1 size: " , x1.size()[2:])
        # # # print ("x1 min: ", x1.min(), "x1 max: ", x1.max())
        # # # print ("x mean:", x1.mean(), "x std: ", x1.std())
        # model = ChannelAttention(16)
        # y1 = model(x1)
        # print (y1.shape)   #[1, 16, 1, 1]