document.getElementById('reg1').addEventListener('submit', function(evt){
   	res();
    evt.preventDefault();
    // console.log('hi');
 	if(vstuname()&&vnid()&&vmobile()&&vemail()&&vbdate()&&vgrad()&&vgender()&&vgov()&&vinitative()&&vorg()) {
        var grad=document.getElementById("grad").value;
   
        if(grad=='facGrad'&&vgradYear()&&vfac()&&vuniv()){
			document.getElementById('reg1').submit();
            return true;
        }
        else if(grad=='facStu'&&vstudyYear()&&vfac()&&vuniv()){
            document.getElementById('reg1').submit();
			return true;
        }
        else if(grad=='schStu'&&vstudyYear()&&vschool()){
			document.getElementById('reg1').submit();
            return true;
        }
    }
	else
		{evt.preventDefault();}
	})


