import pandas as pd
import re
import numpy as np
from collections import Counter
s="a, about, above, after, again, against, all, am, an, and, any, are, as,at, be, because, been, before, being, below, between, both, but, by,can, could, did, do, does, doing, down, during, each, few, for, from,further, had, has, have, having, he, her, here, hers, herself, him,himself, his, how, i, if, in, into, is, it, its, itself, me"
s1="more, most, my, myself, nor, of, on, once, only, or, other, our, ours,ourselves, out, over, own, same, she, subject,should, so, some, such, than,that, the, their, theirs, them, themselves, then, there, these, they,this, those, through, to, too, under, until, up, very, was, we, were,what, when, where, which, while, who, whom, why, with, would, you,your, yours, yourself,yourselves"

def  preprocess1 (text):
            text = text.lower()
            text = re.sub(r'[^a-z\s]', '', text)  
            tokens = text.split()
            return tokens
st=s1+s
rem=s+s1

rem=preprocess1(rem)

class MultinomialNB:
            
        def __init__(self):
               pass
        def  preprocess (self,text):
                    text = text.lower()
                    text = re.sub(r'[^a-z\s]', '', text)  
                    tokens = text.split()
                    return tokens
        def clean(self,s,k):
                    d=[word for word in s if word in k]
                    for words in d:
                        k.remove(words)
                    return k

        def process0(self,X):
                 all_text=" ".join(X.astype(str))
                 tokens=self.preprocess(all_text)
                 return tokens
        def fit(self,X,y):
                X1=self.process0(X)
                h=Counter(X1)
                common1=[word for word, count in h.most_common(len(X1)//10)]
                self.common=self.clean(rem,common1)
                self.voc={w: i for i, w in enumerate(self.common)}
                l_0=y.index[y==0].tolist()
                l_1=y.index[y==1].tolist()
                
                x0=self.process0(X.iloc[l_0])
                x0_C=Counter(x0)
                
                self.freq_0=np.zeros((len(self.common),))
                for word,count in x0_C.items():
                       if word in self.voc:
                              self.freq_0[self.voc[word]]=count
                
               
               
                x1=self.process0(X.iloc[l_1])
                x1_C=Counter(x1)
                self.freq_1=np.zeros((len(self.common),))
                for word,count in x1_C.items():
                       if word in self.voc:
                              self.freq_1[self.voc[word]]=count
                
                
                self.c=len(l_0)/(len(l_0)+len(l_1))
                self.c1=len(l_1)/(len(l_0)+len(l_1))
                
                
                
                b,c=np.array(self.freq_0),np.array(self.freq_1)
                self.prob_0=(b+1)/(np.sum(b)+len(self.common))
                self.prob_1=(c+1)/(np.sum(c)+len(self.common))
            
        def  mpredict(self,text):
                tokens=self.preprocess(text)
                count=Counter(tokens)
                
                valid_words = [w for w in tokens if w in self.voc]
                
                ind = [self.voc[w] for w in valid_words]
                freqt = [count[w] for w in valid_words]

                
               
                
                logc=np.log(self.c)+np.sum(np.log(self.prob_0[ind]) * freqt)
                logc1=np.log(self.c1)+np.sum(np.log(self.prob_1[ind]) * freqt)
                
            
                
                return 0 if logc>logc1 else 1
        def predict(self,lst):
                    
                            
                    if  isinstance(lst,str):
                        return self.mpredict(lst)
                    else:
                          return np.array(pd.Series(lst).apply(self.mpredict))
                            
                            
                            
                            

       