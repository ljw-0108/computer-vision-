import os
os.environ['KERAS_BACKEND']='torch'	# tensorflow 없이 keras 사용
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from keras.datasets import mnist
import matplotlib.pyplot as plt

torch.manual_seed(0)

(x_train,y_train),(x_test,y_test)=mnist.load_data()	# MNIST를 읽고 [0,1] 텐서로 변환
x_train=torch.tensor(x_train,dtype=torch.float32).unsqueeze(1)/255.
x_test=torch.tensor(x_test,dtype=torch.float32).unsqueeze(1)/255.
loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train),batch_size=128,shuffle=True)

zdim=2		# 잠복 공간의 차원 (2차원이라 그림으로 바로 확인 가능)

class AutoEncoder(nn.Module):
    def __init__(self,variational):
        super().__init__()
        self.variational=variational	# False: 오토인코더, True: VAE
        self.encoder=nn.Sequential(nn.Flatten(),nn.Linear(784,512),nn.ReLU(),nn.Linear(512,256),nn.ReLU())
        self.fc_mu=nn.Linear(256,zdim)		# 오토인코더는 z, VAE는 평균 mu
        self.fc_logvar=nn.Linear(256,zdim)	# VAE만 사용: 분산의 로그 log(sigma^2)
        self.decoder=nn.Sequential(nn.Linear(zdim,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,784),nn.Sigmoid())

    def encode(self,x):
        h=self.encoder(x)
        return self.fc_mu(h),self.fc_logvar(h)

    def decode(self,z):
        return self.decoder(z).view(-1,1,28,28)

    def forward(self,x):
        mu,logvar=self.encode(x)
        if self.variational:
            z=mu+torch.exp(0.5*logvar)*torch.randn_like(mu)	# N(mu,sigma^2)에서 z를 샘플링
        else:
            z=mu						# 입력마다 고정된 한 점 z
        return self.decode(z),mu,logvar

def train(model,n_epochs=5):
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    for epoch in range(n_epochs):
        for (x,) in loader:
            x_hat,mu,logvar=model(x)
            loss=F.binary_cross_entropy(x_hat,x,reduction='sum')	# 복원 오차
            if model.variational:	# 잠복 공간이 N(0,I)를 따르도록 하는 KL 항 추가
                loss+=-0.5*torch.sum(1+logvar-mu**2-torch.exp(logvar))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        print('%s epoch %d: loss=%.2f'%('VAE' if model.variational else 'AE',epoch+1,loss.item()/len(x)))
    return model

ae=train(AutoEncoder(variational=False))	# 오토인코더 학습
vae=train(AutoEncoder(variational=True))	# 변이 오토인코더 학습

# 두 테스트 샘플 사이를 잠복공간에서 보간
i=np.random.randint(x_test.shape[0])
j=np.random.randint(x_test.shape[0])
alpha=[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]

plt.figure(figsize=(20,4))
with torch.no_grad():
    for r,(name,model) in enumerate([('AE',ae),('VAE',vae)]):
        z=model.encode(x_test[[i,j]])[0]	# 두 샘플의 잠복 공간 좌표
        zz=torch.stack([(1-a)*z[0]+a*z[1] for a in alpha])	# 두 좌표 사이를 보간
        gen=model.decode(zz)	# 보간 좌표를 디코더로 복원
        for k in range(11):
            plt.subplot(2,11,r*11+k+1)
            plt.imshow(gen[k,0],cmap='gray'); plt.xticks([]); plt.yticks([])
            if k==0: plt.ylabel(name)
plt.show()
# x_test,y_test=x_test[:5000],y_test[:5000]	# 테스트 샘플 5000개

# with torch.no_grad():
#     z_ae=ae.encode(x_test)[0]
#     z_vae=vae.encode(x_test)[0]

# plt.figure(figsize=(12,5))		# 테스트 샘플이 잠복 공간에 놓인 위치를 그림
# for i,(name,z) in enumerate([('AE',z_ae),('VAE',z_vae)]):
#     plt.subplot(1,2,i+1)
#     plt.scatter(z[:,0],z[:,1],c=y_test,cmap='tab10',s=3); plt.colorbar()
#     plt.title(name+' latent space')
# plt.show()

# # 잠복 공간에서 임의의 z를 10개 뽑아 디코더로 새 영상 생성
# lo,hi=z_ae.min(axis=0).values,z_ae.max(axis=0).values
# z1=lo+(hi-lo)*torch.rand(10,zdim)	# AE: 분포를 모르므로 잠복 공간 범위 안에서 균일하게 뽑음
# z2=torch.randn(10,zdim)			# VAE: 표준정규분포 N(0,I)에서 뽑음
# plt.figure(figsize=(20,4))
# with torch.no_grad():
#     for i,(name,model,z) in enumerate([('AE',ae,z1),('VAE',vae,z2)]):
#         gen=model.decode(z)
#         for k in range(10):
#             plt.subplot(2,10,i*10+k+1)
#             plt.imshow(gen[k,0],cmap='gray'); plt.xticks([]); plt.yticks([])
#             plt.title('(%.1f,%.1f)'%(z[k,0],z[k,1]),fontsize=9)
#             if k==0: plt.ylabel(name)
# plt.show()
# #AE는 넓게 분포 되있는것같고 VAE는 0을 중심으로 모여있는것 같음
# #빈공간에서는 vae가 더 잘 생성하는것같음
# VAE가 영상이 더 자연스럽게 변했고 그 이유는 잠재벡터를 정규분포로 제한했기 때문인것같음