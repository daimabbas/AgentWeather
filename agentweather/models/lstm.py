"""Keras LSTM (TensorFlow backend by default), direct multi-horizon forecasts."""
import numpy as np
import pandas as pd
from agentweather.models.training_data import CHANNELS,LOOKBACK,SEQUENCE_COLUMNS,decode_channels


def train_lstm(data,*,epochs=15,batch_size=64,seed=42,verbose=2):
    import keras
    keras.utils.set_random_seed(seed)
    # Keep the outer validation set independent for model promotion.
    ix=np.flatnonzero(data['masks']['train']);cut=int(len(ix)*.85)
    boundary=data['parts'].timestamp_utc.iloc[ix[cut]]
    tr=data['masks']['train'] & ((data['parts'].timestamp_utc + pd.Timedelta(hours=24)) < boundary).to_numpy()
    va=data['masks']['train'] & (data['parts'].timestamp_utc >= boundary).to_numpy()
    if not tr.any() or not va.any():raise ValueError('Insufficient training origins for LSTM inner validation.')
    x=data['seq'];y=data['y'];rain=data['rain']
    xc=x[tr].mean(axis=(0,1));xs=x[tr].std(axis=(0,1));xs=np.where(xs<1e-6,1.,xs)
    yc=y[tr].mean(axis=(0,1));ys=y[tr].std(axis=(0,1));ys=np.where(ys<1e-6,1.,ys)
    x=((x-xc)/xs).astype('float32');y=((y-yc)/ys).astype('float32')
    inp=keras.Input((LOOKBACK,len(SEQUENCE_COLUMNS)),name='past_48_hours')
    z=keras.layers.LSTM(32,name='temporal_encoder')(inp)
    z=keras.layers.Dense(48,activation='relu')(z)
    c=keras.layers.Dense(24*len(CHANNELS))(z)
    c=keras.layers.Reshape((24,len(CHANNELS)),name='continuous')(c)
    p=keras.layers.Dense(24,activation='sigmoid',name='rain_probability')(z)
    model=keras.Model(inp,{'continuous':c,'rain_probability':p})
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),loss={'continuous':'mse','rain_probability':'binary_crossentropy'})
    early=keras.callbacks.EarlyStopping(monitor='val_loss',patience=3,restore_best_weights=True)
    hist=model.fit(x[tr],{'continuous':y[tr],'rain_probability':rain[tr]},validation_data=(x[va],{'continuous':y[va],'rain_probability':rain[va]}),epochs=epochs,batch_size=batch_size,shuffle=False,callbacks=[early],verbose=verbose)
    meta={'input_center':xc,'input_scale':xs,'target_center':yc,'target_scale':ys,'sequence_columns':list(SEQUENCE_COLUMNS),'channels':list(CHANNELS),'lookback':LOOKBACK,'backend':keras.backend.backend(),'early_stop_scope':'inner_train','history':{k:[float(v) for v in a] for k,a in hist.history.items()}}
    return model,meta


def predict_lstm(model,meta,x):
    x=((x-meta['input_center'])/meta['input_scale']).astype('float32')
    p=model.predict(x,batch_size=128,verbose=0)
    continuous=p['continuous']*meta['target_scale']+meta['target_center']
    return decode_channels(continuous,p['rain_probability'])
