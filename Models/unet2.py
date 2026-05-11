import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transform



print('Into Model')

PRINTLOG = False
POOLING = False


class Logs:
    def __init__(self, printlogs = False, pooling = False):
        global PRINTLOG, POOLING
        PRINTLOG = printlogs
        POOLING = pooling
    def __str__(self):
        return f"Printing Generator logs : {PRINTLOG}, Pooling logs : {POOLING}"


class Convblock(nn.Module):
    
    def __init__(self,input_channel,output_channel,kernal=3,stride=1,padding=1,upconve=True):
        
        super().__init__()
       
        self.convblock = nn.Sequential(
            nn.Conv2d(input_channel,output_channel,kernal,stride,padding),
            nn.BatchNorm2d(output_channel),
            nn.ReLU(inplace=True)
            # nn.Conv2d(output_channel,output_channel,3,1),
            # nn.ReLU(inplace=True),
        )
        
    def forward(self,x):
        x = self.convblock(x)
        return x



class Downconv(nn.Module):
    
    def __init__(self,input_channel,output_channel,kernal=4,stride=2,padding=1,upconve=True):
        
        super().__init__()
        

        self.upconvblock = nn.Sequential(
            nn.Conv2d(input_channel,output_channel,kernal,stride,padding),
            ######nn.BatchNorm2d(output_channel),
            nn.ReLU(inplace=True),
            # nn.Conv2d(output_channel,output_channel,3,1),
            # nn.ReLU(inplace=True),
        )
        
    def forward(self,x):
        x = self.upconvblock(x)
        return x


# class Downconv(nn.Module):

#   def __init__(self, input_channel, output_channel, kernal = 4, stride = 2, padding = 1):
#     super().__init__()

#     self.upconvblock = nn.Sequential(
#       nn.Conv2d(input_channel, output_channel, kernal, stride, padding),
#       ##nn.BatchNorm2d(input_channel, output_channel, kernal, stride, padding),
#       nn.ReLU(inplace = True),
#     )
  
#   def forward(self, x):
#     x = self.upconvblock(x)
#     return x

class Upconv(nn.Module):

  def __init__(self, input_channel, output_channel, kernal = 4, stride = 2, padding = 1, output_padding = 0):
    super().__init__()

    self.upconv = nn.Sequential(
      nn.ConvTranspose2d(input_channel, output_channel, kernal, stride, padding, output_padding,),
      ###nn.BatchNorm2d(input_channel, output_channel, kernal, stride, padding),
      nn.ReLU(inplace = True)
    )
  
  def forward(self, x):
    x = self.upconv(x)
    return x


class UNet(nn.Module):
    
    def __init__(self,input_channel,retain=True):

        super().__init__()
        self.conv1 = Convblock(input_channel, 32)
        self.dconv1 = Downconv(32,32)
        self.conv2 = Convblock(32, 64)
        self.dconv2 = Downconv(64, 64)
        self.conv3 = Convblock(64, 128)
        self.dconv3 = Downconv(128, 128)
        self.conv4 = Convblock(128, 256)
        self.dconv4 = Downconv(256, 256)

        self.neck = nn.Conv2d(256, 512, 3, 1,1)#Conv2d(1024, 1024,3,1)
        
        self.upconv4 = Upconv(512,256,4,2,1,0)
        self.Dconv4 =  Convblock(512,256)
        self.upconv3 = Upconv(256,128,4,2,1,0)
        self.Dconv3 =  Convblock(256,128)
        self.upconv2 = Upconv(128,64,4,2,1,0)
        self.Dconv2 =  Convblock(128,64)
        self.upconv1 = Upconv(64,32,4,2,1,0)
        self.Dconv1 =  Convblock(64,32)
        #self.upconv1 = Upconv(32,1,4,2,1,0)
        self.out =     nn.Conv2d(32,1,3,1,1)#Upconv(32,1,4,2,1,0)
        self.retain = retain
        
    def forward(self,x):
        
        # Encoder Network
        
        # Conv down 1
        #67554896hgd-hgtfy
        if PRINTLOG : print('Lay 0 : ',x.shape)
        conv1 = self.conv1(x)
        if PRINTLOG : print('Lay 1 : ',conv1.shape)
        #conv1 = self.conv1_1(conv1)
        pool1 = self.dconv1(conv1)
        # Conv down 2
        if PRINTLOG : print('pool 1 : ',pool1.shape)



        conv2 = self.conv2(pool1)
        if PRINTLOG : print('Lay 2 : ',conv2.shape)
        pool2 = self.dconv2(conv2)
        # Conv down 3
        if PRINTLOG : print('pool 2 : ',pool2.shape)
        conv3 = self.conv3(pool2)
        #conv3 = self.conv3_3(conv3)
        if PRINTLOG : print('Lay 3 : ',conv3.shape)
        pool3 = self.dconv3(conv3)
        # # Conv down 4
        if PRINTLOG : print('pool 3 : ',pool3.shape)

        conv4 = self.conv4(pool3)
        #conv3 = self.conv3_3(conv3)
        if PRINTLOG : print('Lay 4 : ',conv4.shape)
        pool4 = self.dconv4(conv4)
        # # Conv down 4
        if PRINTLOG : print('pool 4 : ',pool4.shape)

        # conv4 = self.conv4(pool3)
        # #conv4 = self.conv4_4(conv4)
        # pool4 = self.conv(conv4,kernel_size=2,stride=2)
        # if PRINTLOG : print('Lay 4 : ',pool4.shape)
        # BottelNeck
        neck = self.neck(pool4)
        if PRINTLOG : print('Neck  : ',neck.shape)
        # Decoder Network
        # Upconv 1
        upconv4 = self.upconv4(neck)
        #print("After first conv : ",upconv4.shape)
        croped = self.crop(conv4,upconv4)
        #print("After crop0 : ",croped.shape)
        concat = torch.cat([upconv4,croped],1)
        #print("Cocated0 : ",concat.shape)
        dconv4 = self.Dconv4(concat)
        if PRINTLOG : print('Conv 4 : ',dconv4.shape)
        # Upconv 1
        upconv3 = self.upconv3(dconv4)
        #print("After first conv : ",upconv3.shape)
        croped = self.crop(conv3,upconv3)
        #print("After crop : ",croped.shape)
        # Making the skip connection 1
        concat = torch.cat([upconv3,croped],1)
        #print("Cocated : ",concat.shape)
        dconv3 = self.Dconv3(concat)
        if PRINTLOG : print('Conv 3 : ',dconv3.shape)
        # Upconv 2
        upconv2 = self.upconv2(dconv3)
        croped = self.crop(conv2,upconv2)
        # Making the skip connection 2
        dconv2 = self.Dconv2(torch.cat([upconv2,croped],1))
        if PRINTLOG : print('Conv 2. : ',dconv2.shape)
        # Upconv 3
        upconv1 = self.upconv1(dconv2)
        #print("=> 1 : ",upconv1.shape)
        croped = self.crop(conv1,upconv1)
        #print('=> 1 : ',croped.shape)
        dconv1 = self.Dconv1(torch.cat([upconv1,croped],1))
        if PRINTLOG : print('Conv 1 : ',dconv1.shape)
        # Output Layer
        out = self.out(dconv1)
        if PRINTLOG : print('Conv 0 : ',out.shape)
        if self.retain == True:
            out = F.interpolate(out,list(x.shape)[2:])
        if PRINTLOG : print('Out : ',out.shape)
        return F.sigmoid(out)
    
    def crop(self,input_tensor,target_tensor):
        # For making the size of the encoder conv layer and the decoder Conv layer same
        _,_,H,W = target_tensor.shape
        return transform.CenterCrop([H,W])(input_tensor)



    